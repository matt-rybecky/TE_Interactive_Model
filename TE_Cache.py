#!/usr/bin/env python3
"""
Transfer Entropy Cache Manager V1.0.0

Rolling window TE (transfer entropy) analysis calculates TE 
matrices for all possible variable combinations with caching.

- Calculate all input→target combinations
- Configuration-based caching system for efficiency
- Support for different window sizes and data frequencies

Author: Matthew Rybecky
Version: V1.0.0
"""

import pandas as pd
import numpy as np
import json
import hashlib
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import time
import warnings
warnings.filterwarnings('ignore')

# Import TE functionality
from TE_Calculator import TECalculator

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TECacheManager:
    """
    Transfer entropy cache manager.
    
    Calculates TE matrices for all variable combinations
    with caching.
    """
    
    def __init__(self, archive_dir: Path = Path('./archive'), 
                 data_dir: Path = Path('./data')):
        """
        Initialize TE cache manager.
        
        Parameters
        ----------
        archive_dir : Path
            Directory for caching calculated results
        data_dir : Path
            Directory containing input data files
        """
        self.archive_dir = Path(archive_dir)
        self.data_dir = Path(data_dir)
        
        # Create directories
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def generate_configuration_hash(self, data_file: str, window_days: int, 
                                  time_col: str = 'timestamp', tau: int = 1) -> str:
        """
        Generate unique hash for configuration to enable caching.
        
        Parameters
        ----------
        data_file : str
            Name of data file
        window_days : int
            Rolling window size in days
        time_col : str
            Time column name
        tau : int
            Time lag parameter
            
        Returns
        -------
        config_hash : str
            Unique hash string for this configuration
        """
        # Create configuration string
        config_str = f"{data_file}_{window_days}days_{time_col}_tau{tau}"
        
        # Generate hash
        config_hash = hashlib.md5(config_str.encode()).hexdigest()[:12]
        
        return config_hash
        
    def get_cached_result_path(self, config_hash: str) -> Tuple[Path, Path]:
        """
        Get paths for cached CSV and JSON results.
        
        Parameters
        ----------
        config_hash : str
            Configuration hash
            
        Returns
        -------
        csv_path : Path
            Path to cached CSV file
        json_path : Path
            Path to cached JSON file
        """
        csv_path = self.archive_dir / f"te_matrix_{config_hash}.csv"
        json_path = self.archive_dir / f"te_matrix_{config_hash}.json"
        
        return csv_path, json_path
        
    def check_cache_exists(self, config_hash: str) -> bool:
        """
        Check if cached results exist for configuration.
        
        Parameters
        ----------
        config_hash : str
            Configuration hash
            
        Returns
        -------
        exists : bool
            True if both CSV and JSON cache files exist
        """
        csv_path, json_path = self.get_cached_result_path(config_hash)
        
        return csv_path.exists() and json_path.exists()
        
    def get_all_variable_combinations(self, df: pd.DataFrame, 
                                    time_col: str = 'timestamp') -> Tuple[List[str], List[str]]:
        """
        Get all possible variable combinations for TE analysis.
        
        Parameters
        ----------
        df : pd.DataFrame
            Input time series data
        time_col : str
            Time column name to exclude from variables
            
        Returns
        -------
        all_variables : List[str]
            All numeric variables available for analysis
        combinations : List[str]
            All possible input→target combination strings
        """
        # Get all numeric columns except time column
        all_variables = [col for col in df.columns 
                        if col != time_col and pd.api.types.is_numeric_dtype(df[col])]
        
        # Create all possible combinations (every variable can be target or input)
        combinations = []
        for target in all_variables:
            for input_var in all_variables:
                if target != input_var:  # Skip self-loops
                    combinations.append(f"{input_var}_to_{target}")
                    
        return all_variables, combinations
        
    def calculate_comprehensive_te_matrix(self, data_file: str, window_days: int = 30,
                                        time_col: str = 'timestamp', tau: int = 1,
                                        n_cores: int = None) -> Dict[str, Any]:
        """
        Calculate transfer entropy for ALL possible variable combinations.
        
        Parameters
        ----------
        data_file : str
            Name of data file in data directory
        window_days : int
            Rolling window size in days
        time_col : str
            Time column name
        tau : int
            Time lag parameter for TE calculation
        n_cores : int, optional
            Number of CPU cores for parallel processing
            
        Returns
        -------
        results : Dict[str, Any]
            Comprehensive results with TE matrices, metadata, and timestamps
        """
        # Generate configuration hash
        config_hash = self.generate_configuration_hash(data_file, window_days, time_col, tau)
        
        # Check cache first
        if self.check_cache_exists(config_hash):
            return self.load_cached_results(config_hash)
        
        # Load data
        data_path = self.data_dir / data_file
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")
            
        df = pd.read_csv(data_path)
        
        # Convert time column to datetime
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.sort_values(time_col).reset_index(drop=True)
        
        # Get all variable combinations
        all_variables, combinations = self.get_all_variable_combinations(df, time_col)
        
        # Initialize rolling window TE calculator
        rw_te = TECalculator(n_cores=n_cores, window_days=window_days, tau=tau)
        
        # Calculate TE for all combinations
        start_time = time.time()
        results = rw_te.run_rolling_analysis(df, all_variables, all_variables, time_col)
        calculation_time = time.time() - start_time
        
        # Get window information for timestamps
        freq, window_points = rw_te.determine_data_frequency(df, time_col)
        window_centers, _ = rw_te.create_rolling_windows(df, window_points)
        timestamps = df[time_col].iloc[window_centers]
        
        # Organize results
        comprehensive_results = {
            'metadata': {
                'data_file': data_file,
                'config_hash': config_hash,
                'window_days': window_days,
                'time_column': time_col,
                'data_frequency': freq,
                'n_timepoints': len(window_centers),
                'n_variables': len(all_variables),
                'n_combinations': len(combinations),
                'calculation_time': calculation_time,
                'generated_at': datetime.now().isoformat(),
                'all_variables': all_variables,
                'version': 'V1.0.0'
            },
            'timestamps': timestamps.dt.strftime('%Y-%m-%d %H:%M:%S').tolist(),
            'timestamps_iso': timestamps.dt.strftime('%Y-%m-%dT%H:%M:%S').tolist(),
            'te_matrix': {}
        }
        
        # Reorganize results into matrix format
        for target_var in all_variables:
            comprehensive_results['te_matrix'][target_var] = {}
            
            # Get TE data for this target
            if target_var in results:
                for combo_name, te_values in results[target_var].items():
                    input_var = combo_name.split('_to_')[0]
                    comprehensive_results['te_matrix'][target_var][input_var] = te_values.tolist()
            
            # Fill in missing combinations with zeros
            for input_var in all_variables:
                if input_var != target_var and input_var not in comprehensive_results['te_matrix'][target_var]:
                    comprehensive_results['te_matrix'][target_var][input_var] = [0.0] * len(window_centers)
        
        # Save to cache
        self.save_results_to_cache(comprehensive_results, config_hash)
        
        return comprehensive_results
        
    def save_results_to_cache(self, results: Dict[str, Any], config_hash: str):
        """
        Save results to both CSV and JSON cache files.
        
        Parameters
        ----------
        results : Dict[str, Any]
            Comprehensive TE results
        config_hash : str
            Configuration hash
        """
        csv_path, json_path = self.get_cached_result_path(config_hash)
        
        # Save JSON for web consumption
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save CSV for compatibility
        self.save_results_csv(results, csv_path)
        
    def save_results_csv(self, results: Dict[str, Any], csv_path: Path):
        """
        Save TE results as CSV file.
        
        Parameters
        ----------
        results : Dict[str, Any]
            Comprehensive TE results
        csv_path : Path
            Path to save CSV file
        """
        # Create DataFrame with timestamps
        df_data = {'timestamp': results['timestamps']}
        
        # Add all TE combinations as columns
        for target_var, input_data in results['te_matrix'].items():
            for input_var, te_values in input_data.items():
                column_name = f"{input_var}_to_{target_var}"
                df_data[column_name] = te_values
                
        df = pd.DataFrame(df_data)
        df.to_csv(csv_path, index=False, float_format='%.6f')
        
    def load_cached_results(self, config_hash: str) -> Dict[str, Any]:
        """
        Load cached results from JSON file.
        
        Parameters
        ----------
        config_hash : str
            Configuration hash
            
        Returns
        -------
        results : Dict[str, Any]
            Cached TE results
        """
        _, json_path = self.get_cached_result_path(config_hash)
        
        with open(json_path, 'r') as f:
            results = json.load(f)
            
        return results
        
    def list_available_data_files(self) -> List[str]:
        """
        List all available CSV data files.
        
        Returns
        -------
        data_files : List[str]
            List of available data file names
        """
        csv_files = list(self.data_dir.glob('*.csv'))
        data_files = [f.name for f in csv_files]
        
        return data_files
        
    def list_cached_configurations(self) -> List[Dict[str, Any]]:
        """
        List all cached configurations with metadata.
        
        Returns
        -------
        cached_configs : List[Dict[str, Any]]
            List of cached configuration metadata
        """
        json_files = list(self.archive_dir.glob('te_matrix_*.json'))
        
        cached_configs = []
        for json_file in json_files:
            try:
                with open(json_file, 'r') as f:
                    results = json.load(f)
                    
                config_info = results['metadata'].copy()
                config_info['cache_file'] = json_file.name
                cached_configs.append(config_info)
                
            except Exception:
                pass
                
        return cached_configs
        
    def get_variable_summary(self, data_file: str) -> Dict[str, Any]:
        """
        Get summary of variables in data file.
        
        Parameters
        ----------
        data_file : str
            Name of data file
            
        Returns
        -------
        summary : Dict[str, Any]
            Variable summary information
        """
        data_path = self.data_dir / data_file
        df = pd.read_csv(data_path, nrows=100)  # Sample for efficiency
        
        # Identify time column
        time_cols = [col for col in df.columns if 'time' in col.lower() or 'date' in col.lower()]
        time_col = time_cols[0] if time_cols else 'timestamp'
        
        # Get numeric variables
        numeric_vars = [col for col in df.columns 
                       if col != time_col and pd.api.types.is_numeric_dtype(df[col])]
        
        summary = {
            'data_file': data_file,
            'n_rows': len(df),  # Use already loaded sample
            'time_column': time_col,
            'n_variables': len(numeric_vars),
            'variables': numeric_vars,
            'n_possible_combinations': len(numeric_vars) * (len(numeric_vars) - 1),
            'version': 'V1.0.0'
        }
        
        return summary


if __name__ == "__main__":
    # Example usage
    print("Transfer Entropy Cache Manager V1.0.0")
    print("Use this module for comprehensive TE matrix calculations with caching")
    
    # Demo
    calc = TECacheManager()
    data_files = calc.list_available_data_files()
    cached_configs = calc.list_cached_configurations()
    
    print(f"\nAvailable data files: {len(data_files)}")
    print(f"Cached configurations: {len(cached_configs)}")