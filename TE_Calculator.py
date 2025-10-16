#!/usr/bin/env python3
"""
Transfer Entropy Calculator V1.0.0

This module implements rolling window transfer entropy calculations with configurable 
windows sliding by single time steps. Designed for atmospheric time series analysis
with parallel processing for multiple target variables.

Mathematical Framework:
- Rolling TE: T_{X→Y}(t) = TE calculated on window [t-window_size/2, t+window_size/2]
- Window slides: t = window_size/2+1, window_size/2+2, ..., N-window_size/2
- Configurable τ: variable time lag between source and target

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
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add NPEET to Python path
npeet_path = Path(__file__).parent / 'NPEET'
if npeet_path.exists():
    sys.path.insert(0, str(npeet_path))

from npeet import entropy_estimators as ee



class TECalculator:
    """
    Rolling window transfer entropy calculator for time series analysis.
    
    Implements configurable-size windows with single time step sliding to analyze
    temporal dynamics of information transfer between atmospheric variables.
    """
    
    def __init__(self, n_cores: int = None, window_days: int = 30, tau: int = 1):
        """
        Initialize rolling window TE calculator.
        
        Parameters
        ----------
        n_cores : int, optional
            Number of CPU cores for parallel processing. 
            Defaults to system cores - 2.
        window_days : int, optional
            Size of rolling window in days. Defaults to 30 days.
        tau : int, optional
            Time lag parameter for TE calculation. Defaults to 1.
        """
            
        # Set up multiprocessing
        if n_cores is None:
            self.n_cores = max(1, cpu_count() - 2)  # Leave 2 cores for system
        else:
            self.n_cores = n_cores
            
        # Store window configuration
        self.window_days = window_days
        self.tau = tau
        
        
    def determine_data_frequency(self, df: pd.DataFrame, time_col: str = 'timestamp') -> Tuple[str, int]:
        """
        Determine data frequency and calculate window size in data points.
        
        Parameters
        ----------
        df : pd.DataFrame
            Time series data with datetime index or column
        time_col : str
            Name of time column if not using index
            
        Returns
        -------
        freq : str
            Data frequency ('1H', '4H', '6H', '12H')
        window_points : int
            Number of data points in 30-day window
        """
        # Get time series
        if time_col in df.columns:
            times = pd.to_datetime(df[time_col])
        else:
            times = df.index
            
        # Calculate median time difference
        time_diffs = times.diff().dropna()
        median_diff = time_diffs.median()
        
        # Determine frequency and calculate window size based on configured days
        hours = median_diff.total_seconds() / 3600
        
        if abs(hours - 1) < 0.1:
            freq = '1H'
            window_points = self.window_days * 24  # points per day * days
        elif abs(hours - 4) < 0.1:
            freq = '4H'
            window_points = self.window_days * 6   # 6 points per day * days
        elif abs(hours - 6) < 0.1:
            freq = '6H'
            window_points = self.window_days * 4   # 4 points per day * days
        elif abs(hours - 12) < 0.1:
            freq = '12H'
            window_points = self.window_days * 2   # 2 points per day * days
        else:
            # Default assumption - calculate based on detected frequency
            freq = f'inferred_{hours:.1f}H'
            points_per_day = 24 / hours
            window_points = int(self.window_days * points_per_day)
            
        return freq, window_points
        
    def create_rolling_windows(self, df: pd.DataFrame, window_points: int) -> Tuple[List[int], List[int]]:
        """
        Create rolling window indices with edge exclusion.
        
        Parameters
        ----------
        df : pd.DataFrame
            Input time series data
        window_points : int
            Number of points in each rolling window
            
        Returns
        -------
        window_centers : List[int]
            Center indices for each window
        valid_indices : List[int]
            Valid data indices (excluding edges)
        """
        n_points = len(df)
        half_window = window_points // 2
        
        # Exclude edges - start at half_window, end at n_points - half_window
        window_centers = list(range(half_window, n_points - half_window))
        valid_indices = list(range(half_window, n_points - half_window))
        
        return window_centers, valid_indices
        
    def calculate_te_single_window(self, source_data: np.ndarray, target_data: np.ndarray) -> float:
        """
        Calculate transfer entropy for single window with configurable time lag τ.
        
        Parameters
        ----------
        source_data : np.ndarray
            Source variable data for window
        target_data : np.ndarray
            Target variable data for window
            
        Returns
        -------
        te : float
            Transfer entropy value in bits
        """
        try:
            # TE(source→target) = I(target_t; source_{t-τ} | target_{t-1})
            # Where τ is the time lag parameter
            
            # Remove NaN values - fix array boolean comparison
            source_mask = ~np.isnan(source_data)
            target_mask = ~np.isnan(target_data)
            mask = source_mask & target_mask
            
            if np.sum(mask) < 10:  # Need minimum points
                return 0.0
                
            source_clean = source_data[mask]
            target_clean = target_data[mask]
            
            if len(source_clean) < 10 or len(target_clean) < 10:
                return 0.0
                
            # Need enough data points for the specified lag
            min_length = max(2, self.tau + 2)  # Need at least tau+2 points
            if len(target_clean) < min_length or len(source_clean) < min_length:
                return 0.0
                
            # Create arrays for TE calculation with configurable tau
            if self.tau == 0:
                # Special case: instantaneous TE
                target_present = target_clean[1:]        # Y_t
                source_present = source_clean[1:]        # X_t (same time)
                target_past = target_clean[:-1]          # Y_{t-1}
            else:
                # General case: TE with lag tau
                target_present = target_clean[self.tau:]     # Y_t (from tau onwards)
                source_past = source_clean[:-self.tau]       # X_{t-tau}
                target_past = target_clean[self.tau-1:-1]    # Y_{t-1}
            
            if len(target_present) < 5:  # Need minimum for KSG
                return 0.0
                
            # Ensure arrays are 2D for NPEET (reshape if needed)
            target_present = target_present.reshape(-1, 1)  # Y_t
            if self.tau == 0:
                source_variable = source_present.reshape(-1, 1)  # X_t (for tau=0)
            else:
                source_variable = source_past.reshape(-1, 1)    # X_{t-tau} (for tau>0)
            target_past = target_past.reshape(-1, 1)            # Y_{t-1}
            
            # Calculate TE using NPEET: I(target_t; source_{t-τ} | target_{t-1})
            # mi(x, y, z) calculates conditional mutual information I(x; y | z)
            # Arguments: source_variable, target_present, target_past, k=3, base=2 (for bits)
            te_bits = ee.mi(source_variable, target_present, target_past, k=3, base=2)
            
            # Validate result and ensure non-negative
            if np.isnan(te_bits) or np.isinf(te_bits) or te_bits < 0:
                return 0.0
            
            return te_bits
            
        except Exception:
            return 0.0
            
    def process_input_target_pair(self, args: Tuple) -> Tuple[str, str, np.ndarray]:
        """
        Process single input→target combination in parallel.
        
        Parameters
        ----------
        args : tuple
            (input_var, target_var, df, window_centers, window_points)
            
        Returns
        -------
        input_var : str
            Input variable name
        target_var : str
            Target variable name
        te_timeseries : np.ndarray
            TE time series for this input→target combination
        """
        input_var, target_var, df, window_centers, window_points = args
        
        if input_var == target_var:
            # Skip self-loops
            return input_var, target_var, np.zeros(len(window_centers))
        
        # Initialize results
        half_window = window_points // 2
        te_timeseries = np.zeros(len(window_centers))
        
        # Calculate TE for each window
        for i, center_idx in enumerate(window_centers):
            # Extract window data
            start_idx = center_idx - half_window
            end_idx = center_idx + half_window
            
            source_window = df[input_var].iloc[start_idx:end_idx].values
            target_window = df[target_var].iloc[start_idx:end_idx].values
            
            # Calculate TE for this window
            te_val = self.calculate_te_single_window(source_window, target_window)
            te_timeseries[i] = te_val
            
        return input_var, target_var, te_timeseries
        
    def run_rolling_analysis(self, df: pd.DataFrame, target_vars: List[str], 
                           input_vars: List[str], time_col: str = 'timestamp') -> Dict[str, Dict[str, np.ndarray]]:
        """
        Run complete rolling window TE analysis with parallel processing.
        
        Parameters
        ----------
        df : pd.DataFrame
            Input time series data
        target_vars : List[str]
            Target variable names
        input_vars : List[str]
            Input variable names
        time_col : str
            Time column name
            
        Returns
        -------
        results : Dict[str, Dict[str, np.ndarray]]
            Nested dict: {target_var: {input_to_target: te_timeseries}}
        """
        # Determine data frequency and window size
        freq, window_points = self.determine_data_frequency(df, time_col)
        
        # Create rolling windows
        window_centers, valid_indices = self.create_rolling_windows(df, window_points)
        
        if len(window_centers) == 0:
            raise ValueError(f"No valid windows - dataset too small for {self.window_days}-day windows")
            
        # Filter variables that exist in data
        valid_targets = [var for var in target_vars if var in df.columns]
        valid_inputs = [var for var in input_vars if var in df.columns]
        
        if not valid_targets or not valid_inputs:
            raise ValueError("No valid variables found in data")
            
        # Create all input→target pairs for parallel processing
        args_list = []
        total_pairs = 0
        for target_var in valid_targets:
            for input_var in valid_inputs:
                args_list.append((input_var, target_var, df, window_centers, window_points))
                total_pairs += 1
                
        start_time = time.time()
        
        # Run parallel processing by input→target pairs
        with Pool(processes=self.n_cores) as pool:
            parallel_results = pool.map(self.process_input_target_pair, args_list)
            
        # Organize results by target
        results = {}
        for input_var, target_var, te_timeseries in parallel_results:
            if target_var not in results:
                results[target_var] = {}
            
            # Skip self-loops (will be all zeros)
            if input_var != target_var:
                results[target_var][f"{input_var}_to_{target_var}"] = te_timeseries
            
        return results
        
    def save_results_csv(self, results: Dict[str, Dict[str, np.ndarray]], 
                        df: pd.DataFrame, window_centers: List[int], 
                        output_dir: Path, time_col: str = 'timestamp'):
        """
        Save TE time series results to CSV files.
        
        Parameters
        ----------
        results : Dict[str, Dict[str, np.ndarray]]
            TE results from rolling analysis
        df : pd.DataFrame
            Original time series data
        window_centers : List[int]
            Window center indices
        output_dir : Path
            Output directory for CSV files
        time_col : str
            Time column name
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get timestamps for window centers
        if time_col in df.columns:
            timestamps = df[time_col].iloc[window_centers]
        else:
            timestamps = df.index[window_centers]
            
        # Save results for each target
        for target_var, te_data in results.items():
            # Create DataFrame for this target
            result_df = pd.DataFrame({'timestamp': timestamps})
            
            # Add TE columns
            for source_target, te_values in te_data.items():
                result_df[source_target] = te_values
                
            # Save to CSV
            output_file = output_dir / f'rolling_te_{target_var}.csv'
            result_df.to_csv(output_file, index=False, float_format='%.6f')


if __name__ == "__main__":
    # Example usage
    print("Transfer Entropy Calculator V1.0.0")
    print("Import this module and use TECalculator class")