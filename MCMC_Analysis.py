#!/usr/bin/env python3
"""
Transfer Entropy Monte Carlo Noise Analysis V1.0.0

This module implements confidence interval estimation using Monte Carlo 
noise injection methods for transfer entropy calculations.

Mathematical Framework:
- For each time point t in TE time series:
  - Extract 30-day window around time t
  - Generate n_monte_carlo noise-injected versions of this window
  - Calculate TE for each noisy version
  - Derive confidence intervals from the distribution
- Noise injection: X_noisy = X_original + α * noise_signal
  where α controls noise intensity relative to signal variance

This approach correctly assesses how much of the observed TE is due to
genuine information transfer vs. random fluctuations.

Author: Matthew Rybecky
Version: V1.0.0
"""

import pandas as pd
import numpy as np
import sys
import time
import logging
from pathlib import Path
from multiprocessing import Pool, cpu_count
from typing import List, Dict, Tuple, Optional, Callable
import warnings
from functools import partial
from datetime import datetime

warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add NPEET to Python path
npeet_path = Path(__file__).parent / 'NPEET'
if npeet_path.exists():
    sys.path.insert(0, str(npeet_path))

# Import NPEET
from npeet import entropy_estimators as ee

# Noise generation functions
def generate_white_noise(length: int) -> np.ndarray:
    """Generate white noise (independent Gaussian)."""
    return np.random.normal(0, 1, length)


def generate_brown_noise(length: int) -> np.ndarray:
    """Generate brown noise (random walk / integrated white noise)."""
    white = np.random.normal(0, 1, length)
    brown = np.cumsum(white)
    # Normalize to unit variance
    return brown / np.std(brown)


def generate_red_noise(length: int, alpha: float = 1.0) -> np.ndarray:
    """Generate red noise (1/f^alpha power spectrum)."""
    # Generate white noise in frequency domain
    freqs = np.fft.fftfreq(length)
    freqs[0] = 1  # Avoid division by zero
    
    # Create 1/f^alpha spectrum
    spectrum = 1.0 / (np.abs(freqs) ** alpha)
    spectrum[0] = 0  # DC component
    
    # Generate random phases
    phases = np.random.uniform(0, 2*np.pi, length)
    
    # Combine amplitude and phase
    fourier_coeff = np.sqrt(spectrum) * np.exp(1j * phases)
    
    # Transform back to time domain and take real part
    red_noise = np.real(np.fft.ifft(fourier_coeff))
    
    # Normalize to unit variance
    if np.std(red_noise) > 0:
        red_noise = red_noise / np.std(red_noise)
    
    return red_noise


# Standalone functions for multiprocessing
def calculate_te_single_window_standalone(source_data: np.ndarray, target_data: np.ndarray, tau: int = 0) -> float:
    """Calculate transfer entropy for single window (standalone for multiprocessing)."""
    try:
        # Remove NaN values
        source_mask = ~np.isnan(source_data)
        target_mask = ~np.isnan(target_data)
        mask = source_mask & target_mask
        
        if np.sum(mask) < 10:
            return 0.0
            
        source_clean = source_data[mask]
        target_clean = target_data[mask]
        
        if len(source_clean) < 10 or len(target_clean) < 10:
            return 0.0
            
        # Need enough data points for the specified lag
        min_length = max(2, tau + 2)
        if len(target_clean) < min_length or len(source_clean) < min_length:
            return 0.0
            
        # Create arrays for TE calculation with configurable tau
        if tau == 0:
            # Special case: instantaneous TE
            target_present = target_clean[1:]        # Y_t
            source_present = source_clean[1:]        # X_t (same time)
            target_past = target_clean[:-1]          # Y_{t-1}
        else:
            # General case: TE with lag tau
            target_present = target_clean[tau:]      # Y_t (from tau onwards)
            source_past = source_clean[:-tau]        # X_{t-tau}
            target_past = target_clean[tau-1:-1]     # Y_{t-1}
        
        if len(target_present) < 5:
            return 0.0
            
        # Ensure arrays are 2D for NPEET
        target_present = target_present.reshape(-1, 1)
        if tau == 0:
            source_variable = source_present.reshape(-1, 1)
        else:
            source_variable = source_past.reshape(-1, 1)
        target_past = target_past.reshape(-1, 1)
        
        # Calculate TE using NPEET
        te_bits = ee.mi(source_variable, target_present, target_past, k=3, base=2)
        
        # Validate result
        if np.isnan(te_bits) or np.isinf(te_bits) or te_bits < 0:
            return 0.0
        
        return te_bits
        
    except Exception:
        return 0.0


def mcmc_noise_injection_single_window(args: Tuple) -> Dict:
    """
    Calculate Monte Carlo confidence intervals for a single time window using noise injection.
    
    Uses noise injection rather than resampling to preserve temporal structure.
    """
    (window_data, source_var, target_var, tau, n_monte_carlo_samples, window_idx, 
     time_point, noise_type, noise_intensity) = args
    
    try:
        # Extract source and target data for this window
        source_window = window_data[source_var].values
        target_window = window_data[target_var].values
        
        # Calculate original TE for this window
        original_te = calculate_te_single_window_standalone(source_window, target_window, tau)
        
        # Calculate data characteristics for noise scaling
        source_std = np.nanstd(source_window)
        target_std = np.nanstd(target_window)
        window_length = len(source_window)
        
        # Generate Monte Carlo samples by adding noise to original data
        monte_carlo_te_values = []
        noise_magnitudes = []
        
        for sample_idx in range(n_monte_carlo_samples):
            # Generate noise for source and target
            if noise_type == 'white':
                source_noise = generate_white_noise(window_length)
                target_noise = generate_white_noise(window_length)
            elif noise_type == 'brown':
                source_noise = generate_brown_noise(window_length)
                target_noise = generate_brown_noise(window_length)
            elif noise_type == 'red':
                source_noise = generate_red_noise(window_length, alpha=1.0)
                target_noise = generate_red_noise(window_length, alpha=1.0)
            else:
                raise ValueError(f"Unknown noise type: {noise_type}")
            
            # Scale noise by intensity and data standard deviation
            source_noise_scaled = source_noise * noise_intensity * source_std
            target_noise_scaled = target_noise * noise_intensity * target_std
            
            # Add noise to original data
            source_noisy = source_window + source_noise_scaled
            target_noisy = target_window + target_noise_scaled
            
            # Store noise magnitude for diagnostics
            noise_magnitudes.append(np.std(source_noise_scaled))
            
            # Calculate TE for noisy data
            mc_te = calculate_te_single_window_standalone(source_noisy, target_noisy, tau)
            monte_carlo_te_values.append(mc_te)
        
        # Calculate confidence intervals from Monte Carlo distribution
        if len(monte_carlo_te_values) > 0:
            monte_carlo_array = np.array(monte_carlo_te_values)
            
            # Remove any NaN or infinite values
            monte_carlo_clean = monte_carlo_array[np.isfinite(monte_carlo_array)]
            
            if len(monte_carlo_clean) > 0:
                lower_ci = np.percentile(monte_carlo_clean, 2.5)
                upper_ci = np.percentile(monte_carlo_clean, 97.5)
                monte_carlo_mean = np.mean(monte_carlo_clean)
                monte_carlo_std = np.std(monte_carlo_clean)
                n_valid = len(monte_carlo_clean)
            else:
                lower_ci = upper_ci = monte_carlo_mean = original_te
                monte_carlo_std = 0.0
                n_valid = 1
        else:
            lower_ci = upper_ci = monte_carlo_mean = original_te
            monte_carlo_std = 0.0
            n_valid = 1
        
        result = {
            'window_idx': window_idx,
            'time_point': time_point,
            'original_te': original_te,
            'lower_ci': lower_ci,
            'upper_ci': upper_ci,
            'monte_carlo_mean': monte_carlo_mean,
            'monte_carlo_std': monte_carlo_std,
            'monte_carlo_values': monte_carlo_te_values,
            'n_monte_carlo_samples': len(monte_carlo_te_values),
            'n_valid_monte_carlo': n_valid,
            'noise_type': noise_type,
            'noise_intensity': noise_intensity
        }
        
        
        return result
        
    except Exception:
        return {
            'window_idx': window_idx,
            'time_point': time_point,
            'original_te': 0.0,
            'lower_ci': 0.0,
            'upper_ci': 0.0,
            'monte_carlo_mean': 0.0,
            'monte_carlo_std': 0.0,
            'monte_carlo_values': [0.0],
            'n_monte_carlo_samples': 1,
            'noise_type': noise_type,
            'noise_intensity': noise_intensity
        }


class MCMCNoiseAnalyzer:
    """
    Monte Carlo noise injection analyzer for transfer entropy confidence intervals.
    
    Uses controlled noise injection to assess the robustness of information 
    transfer estimates while preserving temporal structure.
    """
    
    def __init__(self, confidence_level: float = 0.95, n_cores: int = None):
        """
        Initialize Monte Carlo noise analyzer.
        
        Parameters
        ----------
        confidence_level : float, optional
            Confidence level for intervals (default 0.95 for 95% CI)
        n_cores : int, optional
            Number of CPU cores for parallel processing.
            Defaults to system cores - 2.
        """
        
        # Set up multiprocessing
        if n_cores is None:
            self.n_cores = max(1, cpu_count() - 2)  # Leave 2 cores for system
        else:
            self.n_cores = n_cores
            
        self.confidence_level = confidence_level
        self.lower_percentile = 2.5
        self.upper_percentile = 97.5
        
    
    def determine_data_frequency(self, df: pd.DataFrame, time_col: str, window_days: int) -> Tuple[str, int]:
        """Determine data frequency and calculate window size in data points."""
        # Get time series
        if time_col in df.columns:
            times = pd.to_datetime(df[time_col])
        else:
            times = df.index
            
        # Calculate median time difference
        time_diffs = times.diff().dropna()
        median_diff = time_diffs.median()
        
        # Determine frequency and calculate window size
        hours = median_diff.total_seconds() / 3600
        
        if abs(hours - 1) < 0.1:
            freq = '1H'
            window_points = window_days * 24
        elif abs(hours - 4) < 0.1:
            freq = '4H'
            window_points = window_days * 6
        elif abs(hours - 6) < 0.1:
            freq = '6H'
            window_points = window_days * 4
        elif abs(hours - 12) < 0.1:
            freq = '12H'
            window_points = window_days * 2
        else:
            freq = f'inferred_{hours:.1f}H'
            points_per_day = 24 / hours
            window_points = int(window_days * points_per_day)
            
        return freq, window_points
    
    def create_rolling_windows(self, df: pd.DataFrame, window_points: int, time_col: str) -> List[Tuple[pd.DataFrame, int, pd.Timestamp]]:
        """Create rolling windows with their data and metadata."""
        n_points = len(df)
        half_window = window_points // 2
        
        # Get time column for timestamps
        if time_col in df.columns:
            times = pd.to_datetime(df[time_col])
        else:
            times = df.index
        
        windows = []
        
        # Create windows excluding edges
        for center_idx in range(half_window, n_points - half_window):
            start_idx = center_idx - half_window
            end_idx = center_idx + half_window
            
            # Extract window data
            window_data = df.iloc[start_idx:end_idx].copy().reset_index(drop=True)
            window_timestamp = times.iloc[center_idx]
            
            windows.append((window_data, center_idx, window_timestamp))
        
        return windows
    
    def calculate_noise_confidence_intervals(self, data_file: str, target_var: str,
                                     input_vars: List[str], window_days: int = 30,
                                     tau: int = 0, time_col: str = 'time',
                                     n_monte_carlo_samples: int = 100, noise_type: str = 'white',
                                     noise_intensity: float = 0.1,
                                     progress_callback: Optional[Callable] = None) -> Dict:
        """
        Calculate Monte Carlo confidence intervals with noise injection.
        
        Parameters
        ----------
        data_file : str
            Path to data file
        target_var : str
            Target variable name
        input_vars : List[str]
            Input variable names
        window_days : int
            Rolling window size in days
        tau : int
            Time lag parameter
        time_col : str
            Time column name
        n_monte_carlo_samples : int
            Number of Monte Carlo samples per window
        noise_type : str
            Type of noise ('white', 'brown', 'red')
        noise_intensity : float
            Noise intensity as fraction of signal std
        progress_callback : callable, optional
            Function to report progress
            
        Returns
        -------
        results : Dict
            Monte Carlo noise injection confidence interval results
        """
        start_time = time.time()
        
        if progress_callback:
            progress_callback(f"Loading data and preparing windows for {noise_type} noise injection...")
        
        # Validate noise type
        valid_noise_types = ['white', 'brown', 'red']
        if noise_type not in valid_noise_types:
            raise ValueError(f"Invalid noise type '{noise_type}'. Must be one of {valid_noise_types}")
        
        # Load data
        data_path = Path(data_file)
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_file}")
        
        data = pd.read_csv(data_path)
        
        # Determine data frequency and create windows
        freq, window_points = self.determine_data_frequency(data, time_col, window_days)
        windows = self.create_rolling_windows(data, window_points, time_col)
        
        if len(windows) == 0:
            raise ValueError(f"No valid windows for {window_days}-day windows")
        
        # Initialize results structure
        ci_results = {target_var: {}}
        
        # Process each input variable
        for input_idx, input_var in enumerate(input_vars):
            if progress_callback:
                progress_callback(f"Processing {input_var} → {target_var} with {noise_type} noise ({input_idx + 1}/{len(input_vars)})")
            
            # Create arguments for parallel processing - one per time window
            monte_carlo_args = []
            for window_idx, (window_data, center_idx, timestamp) in enumerate(windows):
                monte_carlo_args.append((
                    window_data, input_var, target_var, tau, n_monte_carlo_samples, 
                    window_idx, timestamp, noise_type, noise_intensity
                ))
            
            if progress_callback:
                progress_callback(f"Running parallel {noise_type} noise injection for {len(windows)} windows")
            
            # Calculate Monte Carlo CI for all windows in parallel
            
            with Pool(processes=self.n_cores) as pool:
                window_results = pool.map(mcmc_noise_injection_single_window, monte_carlo_args)
            
            # Sort results by window index to maintain temporal order
            window_results.sort(key=lambda x: x['window_idx'])
            
            # Convert to time series CI format
            time_series_ci = []
            for result in window_results:
                time_series_ci.append({
                    'original_te': result['original_te'],
                    'lower_ci': result['lower_ci'],
                    'upper_ci': result['upper_ci'],
                    'monte_carlo_mean': result['monte_carlo_mean'],
                    'monte_carlo_std': result['monte_carlo_std'],
                    'n_monte_carlo_samples': result['n_monte_carlo_samples']
                })
            
            # Store results with noise parameters
            ci_results[target_var][input_var] = {
                'time_series_ci': time_series_ci,
                'metadata': {
                    'n_time_points': len(time_series_ci),
                    'n_monte_carlo_samples_per_window': n_monte_carlo_samples,
                    'confidence_level': self.confidence_level,
                    'window_days': window_days,
                    'tau': tau,
                    'method': 'monte_carlo_noise_injection',
                    'noise_type': noise_type,
                    'noise_intensity': noise_intensity,
                    'n_cores_used': self.n_cores,
                    'data_frequency': freq,
                    'window_points': window_points
                }
            }
            
        
        # Add overall metadata
        elapsed_time = time.time() - start_time
        ci_results['metadata'] = {
            'data_file': Path(data_file).name,
            'target_var': target_var,
            'input_vars': input_vars,
            'n_monte_carlo_samples_per_window': n_monte_carlo_samples,
            'confidence_level': self.confidence_level,
            'method': 'monte_carlo_noise_injection',
            'noise_type': noise_type,
            'noise_intensity': noise_intensity,
            'calculation_time': elapsed_time,
            'n_cores_used': self.n_cores,
            'n_time_windows': len(windows),
            'timestamp': datetime.now().isoformat(),
            'version': 'V1.0.0'
        }
        
        if progress_callback:
            progress_callback(f"Monte Carlo analysis complete in {elapsed_time:.1f} seconds")
        
        return ci_results
    
    def extract_ci_time_series(self, ci_results: Dict) -> Dict[str, pd.DataFrame]:
        """Extract confidence interval time series for plotting."""
        ci_time_series = {}
        
        for target_var, target_data in ci_results.items():
            if target_var == 'metadata':
                continue
                
            for input_var, input_data in target_data.items():
                if 'time_series_ci' not in input_data:
                    continue
                
                # Extract time series data
                time_series_ci = input_data['time_series_ci']
                
                df_data = {
                    'original_te': [point['original_te'] for point in time_series_ci],
                    'lower_ci': [point['lower_ci'] for point in time_series_ci],
                    'upper_ci': [point['upper_ci'] for point in time_series_ci],
                    'monte_carlo_mean': [point['monte_carlo_mean'] for point in time_series_ci],
                    'monte_carlo_std': [point['monte_carlo_std'] for point in time_series_ci]
                }
                
                df = pd.DataFrame(df_data)
                df['relationship'] = f"{input_var} → {target_var}"
                
                ci_time_series[f"{input_var}_to_{target_var}"] = df
        
        return ci_time_series


if __name__ == "__main__":
    # Example usage
    print("Monte Carlo Transfer Entropy Noise Analysis V1.0.0")
    print("Noise types: white (independent), brown (random walk), red (1/f)")
    print("Import this module and use MCMCNoiseAnalyzer class")