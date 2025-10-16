#!/usr/bin/env python3
"""
Transfer Entropy Plotting Utilities V1.0.0

This module creates stacked time series plots showing transfer entropy contributions
from multiple input variables to a target variable over time. 

Author: Matthew Rybecky
Version: V1.0.0
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logger = logging.getLogger(__name__)


class TEPlotter:
    """
    Visualization class for rolling window transfer entropy results.
    
    Creates stacked time series plots showing how TE contributions from
    multiple input variables evolve over time for each target variable.
    """
    
    def __init__(self, smoothing_method: str = 'rolling'):
        """Initialize the plotter with publication-ready styling."""
        # Set publication style
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.rcParams.update({
            'font.size': 12,
            'axes.titlesize': 14,
            'axes.labelsize': 12,
            'legend.fontsize': 10,
            'figure.figsize': (14, 8),
            'figure.dpi': 300,
            'lines.linewidth': 1.5,
            'axes.linewidth': 1.0,
            'grid.alpha': 0.3
        })
        
        # Define color palette for different input variables
        self.colors = plt.cm.Set3(np.linspace(0, 1, 12))  # 12 distinct colors
        
        # Store smoothing method
        self.smoothing_method = smoothing_method
        
    def simple_smoothing(self, x_data: np.ndarray, y_data: np.ndarray, 
                        smooth_factor: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simple rolling average smoothing with interpolation.
        
        Parameters
        ----------
        x_data : np.ndarray
            X coordinates (time indices)
        y_data : np.ndarray
            Y coordinates (TE values)
        smooth_factor : int
            Factor to increase point density for interpolation
            
        Returns
        -------
        x_smooth : np.ndarray
            Smoothed x coordinates
        y_smooth : np.ndarray
            Smoothed y coordinates
        """
        try:
            # Apply rolling average smoothing
            window_size = max(5, len(y_data) // 20)
            y_df = pd.Series(y_data)
            y_smoothed = y_df.rolling(window=window_size, center=True, min_periods=1).mean().values
            
            # Create high-density interpolation
            x_smooth = np.linspace(x_data.min(), x_data.max(), len(x_data) * smooth_factor)
            y_smooth = np.interp(x_smooth, x_data, y_smoothed)
            
            # Ensure non-negative values for TE
            y_smooth = np.maximum(y_smooth, 0.0)
            
            return x_smooth, y_smooth
            
        except Exception:
            return x_data, y_data
                
    def prepare_stacking_data(self, te_data: Dict[str, np.ndarray], 
                            timestamps: pd.Series) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare data for stacked area plot with proper ordering.
        
        Parameters
        ----------
        te_data : Dict[str, np.ndarray]
            TE time series for each input→target combination
        timestamps : pd.Series
            Time stamps for each data point
            
        Returns
        -------
        time_numeric : np.ndarray
            Numeric time array for plotting
        stacked_data : np.ndarray
            2D array where each row is cumulative TE contributions
        variable_names : List[str]
            Names of input variables (for legend)
        """
        # Convert timestamps to numeric for smooth interpolation
        time_numeric = mdates.date2num(pd.to_datetime(timestamps))
        
        # Extract variable names and TE data
        variable_names = []
        te_arrays = []
        
        for var_combo, te_values in te_data.items():
            # Extract source variable name (before '_to_')
            source_var = var_combo.split('_to_')[0]
            variable_names.append(source_var)
            te_arrays.append(te_values)
            
        # Convert to numpy array
        te_matrix = np.array(te_arrays)  # Shape: (n_variables, n_timepoints)
        
        # Create stacked data (cumulative sum)
        stacked_data = np.zeros_like(te_matrix)
        stacked_data[0] = te_matrix[0]  # First variable
        
        for i in range(1, len(te_matrix)):
            stacked_data[i] = stacked_data[i-1] + te_matrix[i]
            
        return time_numeric, stacked_data, variable_names
        
    def create_stacked_plot(self, te_data: Dict[str, np.ndarray], 
                          timestamps: pd.Series, target_var: str,
                          output_path: Path, title: str = None,
                          smooth_curves: bool = True) -> Path:
        """
        Create stacked area plot for single target variable.
        
        Parameters
        ----------
        te_data : Dict[str, np.ndarray]
            TE time series data for target variable
        timestamps : pd.Series
            Timestamps for data points
        target_var : str
            Target variable name
        output_path : Path
            Output file path
        title : str, optional
            Custom plot title
        smooth_curves : bool
            Whether to apply smooth curve interpolation
            
        Returns
        -------
        output_path : Path
            Path to saved plot
        """
        if not te_data:
            return None
            
        # Prepare data for stacking
        time_numeric, stacked_data, variable_names = self.prepare_stacking_data(te_data, timestamps)
        
        if len(variable_names) == 0:
            return None
            
        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(14, 8))
        
        # Apply simple smoothing
        if smooth_curves and len(time_numeric) > 10:
            smooth_factor = 20
            
            time_smooth_all = []
            stacked_smooth_all = []
            
            for i in range(len(stacked_data)):
                try:
                    time_smooth, stack_smooth = self.simple_smoothing(
                        time_numeric, stacked_data[i], smooth_factor=smooth_factor
                    )
                    time_smooth_all.append(time_smooth)
                    stacked_smooth_all.append(stack_smooth)
                except Exception:
                    # Fallback to original data
                    time_smooth_all.append(time_numeric)
                    stacked_smooth_all.append(stacked_data[i])
                    
            # Use first smoothed time array
            plot_time = time_smooth_all[0]
            plot_stacked = np.array(stacked_smooth_all)
        else:
            plot_time = time_numeric
            plot_stacked = stacked_data
            
        # Create stacked area plot
        bottom = np.zeros(len(plot_time))
        
        for i, var_name in enumerate(variable_names):
            if i == 0:
                # First variable - plot from zero
                y_values = plot_stacked[i]
            else:
                # Subsequent variables - plot the difference
                y_values = plot_stacked[i] - plot_stacked[i-1]
                
            # Use distinct color
            color = self.colors[i % len(self.colors)]
            
            # Create filled area
            ax.fill_between(plot_time, bottom, bottom + y_values, 
                          color=color, alpha=0.7, label=var_name,
                          edgecolor='white', linewidth=0.5)
            
            bottom += y_values
            
        # Formatting
        ax.set_ylabel('Transfer Entropy (bits)', fontsize=12)
        ax.set_xlabel('Time', fontsize=12)
        
        if title:
            ax.set_title(title, fontsize=14, fontweight='bold')
        else:
            ax.set_title(f'Transfer Entropy Contributions to {target_var}', 
                        fontsize=14, fontweight='bold')
            
        # Format x-axis for dates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_minor_locator(mdates.WeekdayLocator())
        
        # Rotate date labels
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Add legend
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', 
                 frameon=True, fancybox=True, shadow=True)
        
        # Add grid
        ax.grid(True, alpha=0.3)
        
        # Tight layout
        plt.tight_layout()
        
        # Save plot
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return output_path
        
    def create_all_stacked_plots(self, results: Dict[str, Dict[str, np.ndarray]],
                               timestamps: pd.Series, output_dir: Path,
                               smooth_curves: bool = True) -> List[Path]:
        """
        Create stacked plots for all target variables.
        
        Parameters
        ----------
        results : Dict[str, Dict[str, np.ndarray]]
            Complete TE results from rolling analysis
        timestamps : pd.Series
            Timestamps for data points
        output_dir : Path
            Output directory for plots
        smooth_curves : bool
            Whether to apply smooth curve interpolation
            
        Returns
        -------
        plot_paths : List[Path]
            Paths to all created plots
        """
        plot_paths = []
        plots_dir = output_dir / 'stacked_plots'
        
        for target_var, te_data in results.items():
            output_path = plots_dir / f'rolling_te_stacked_{target_var}.png'
            
            plot_path = self.create_stacked_plot(
                te_data, timestamps, target_var, output_path,
                smooth_curves=smooth_curves
            )
            
            if plot_path:
                plot_paths.append(plot_path)
                
        return plot_paths


if __name__ == "__main__":
    # Example usage
    print("Transfer Entropy Plotting Utilities V1.0.0")
    print("Import this module and use TEPlotter class")