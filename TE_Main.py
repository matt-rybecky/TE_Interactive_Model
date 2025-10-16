#!/usr/bin/env python3
"""
Transfer Entropy Visualization Application V1.0.0

Interactive desktop application for calculating and visualizing transfer entropy
in atmospheric time series data with Monte Carlo uncertainty quantification.

Usage:
    python TE_Main.py

Author: Matthew Rybecky
Version: V1.0.0
"""

import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from pathlib import Path
import sys
import threading
import time
from datetime import datetime
from multiprocessing import cpu_count

# Add NPEET to Python path
npeet_path = Path(__file__).parent / 'NPEET'
if npeet_path.exists():
    sys.path.insert(0, str(npeet_path))

# Import TE modules
from TE_Calculator import TECalculator
from TE_Cache import TECacheManager
from MCMC_Analysis import MCMCNoiseAnalyzer
import json
import hashlib

class TEMainApplication:
    """
    Transfer Entropy Visualization Application V1.0.0
    
    A comprehensive GUI application for calculating and visualizing transfer entropy
    in atmospheric time series data with Monte Carlo uncertainty quantification capabilities.
    
    Parameters
    ----------
    root : tk.Tk
        Root tkinter window object
        
    Attributes
    ----------
    data_dir : Path
        Directory containing input CSV data files
    archive_dir : Path  
        Directory for cached calculation results
    te_results : dict
        Calculated transfer entropy results matrix
    mcmc_results : dict
        Monte Carlo confidence interval results
    """
    
    def __init__(self, root):
        """
        Initialize the Transfer Entropy Visualization Application.
        
        Parameters
        ----------
        root : tk.Tk
            Root tkinter window object
        """
        self.root = root
        self.root.title("Transfer Entropy Visualization V1.0.0")
        self.root.geometry("1200x800")
        
        # Data directory - look for data in current directory first, then ask user
        self.data_dir = Path('./data')
        self.archive_dir = Path(__file__).parent / 'archive'
        
        # Create directories
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize core components
        self.te_calculator = TECalculator()
        self.cache_manager = TECacheManager()
        
        # State variables
        self.current_data = None
        self.te_results = None
        self.mcmc_results = None
        self.calculation_thread = None
        
        self.create_widgets()
        self.load_available_files()
        
    def create_widgets(self):
        """
        Create and configure the main GUI widgets with tabbed interface.
        
        Creates a two-tab interface with TE Analysis and Confidence Intervals tabs.
        Configures grid layout and widget styling for responsive design.
        """
        
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Create main TE analysis tab
        self.te_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.te_tab, text="Transfer Entropy Analysis")
        
        # Create MCMC confidence interval tab
        self.mcmc_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.mcmc_tab, text="Monte Carlo Analysis")
        
        # Setup both tabs
        self.create_te_analysis_tab()
        self.create_mcmc_tab()
        
        # Configure grid weights for main frame and notebook
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(0, weight=1)
    
    def create_te_analysis_tab(self):
        """Create the main Transfer Entropy analysis tab"""
        
        # Configuration frame
        config_frame = ttk.LabelFrame(self.te_tab, text="Configuration", padding="10")
        config_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Data file selection
        ttk.Label(config_frame, text="Data File:").grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        self.file_var = tk.StringVar()
        self.file_combo = ttk.Combobox(config_frame, textvariable=self.file_var, width=40, state="readonly")
        self.file_combo.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(0, 10))
        self.file_combo.bind('<<ComboboxSelected>>', self.on_file_selected)
        
        # File info label
        self.file_info_var = tk.StringVar(value="Select a data file...")
        ttk.Label(config_frame, textvariable=self.file_info_var, foreground="blue").grid(row=0, column=2, sticky=tk.W)
        
        # Window size
        ttk.Label(config_frame, text="Window Size (days):").grid(row=1, column=0, sticky=tk.W, padx=(0, 5))
        self.window_var = tk.IntVar(value=30)
        window_spin = ttk.Spinbox(config_frame, from_=1, to=365, textvariable=self.window_var, width=10)
        window_spin.grid(row=1, column=1, sticky=tk.W, padx=(0, 10))
        
        # Time column
        ttk.Label(config_frame, text="Time Column:").grid(row=2, column=0, sticky=tk.W, padx=(0, 5))
        self.time_col_var = tk.StringVar(value="time")
        time_entry = ttk.Entry(config_frame, textvariable=self.time_col_var, width=15)
        time_entry.grid(row=2, column=1, sticky=tk.W, padx=(0, 10))
        
        # Time lag (tau) parameter
        ttk.Label(config_frame, text="Time Lag (τ):").grid(row=3, column=0, sticky=tk.W, padx=(0, 5))
        self.tau_var = tk.IntVar(value=1)
        tau_combo = ttk.Combobox(config_frame, textvariable=self.tau_var, width=10, state="readonly")
        tau_combo['values'] = (0, 1, 2, 3, 6, 12)
        tau_combo.set(1)  # Default to τ=1 (traditional TE)
        tau_combo.grid(row=3, column=1, sticky=tk.W, padx=(0, 10))
        
        # Tau info label
        self.tau_info_var = tk.StringVar(value="τ=1: Traditional TE (Y_t; X_{t-1} | Y_{t-1})")
        ttk.Label(config_frame, textvariable=self.tau_info_var, foreground="darkgreen", font=('TkDefaultFont', 8)).grid(row=3, column=2, sticky=tk.W)
        tau_combo.bind('<<ComboboxSelected>>', self.on_tau_changed)
        
        # Number of workers parameter
        ttk.Label(config_frame, text="Parallel Workers:").grid(row=4, column=0, sticky=tk.W, padx=(0, 5))
        self.n_workers_var = tk.IntVar(value=max(1, cpu_count() - 2))  # Default: cores - 2
        workers_spin = ttk.Spinbox(config_frame, from_=1, to=cpu_count(), textvariable=self.n_workers_var, width=10)
        workers_spin.grid(row=4, column=1, sticky=tk.W, padx=(0, 10))
        
        # Workers info label
        self.workers_info_var = tk.StringVar(value=f"Cores available: {cpu_count()}, recommended: {max(1, cpu_count() - 2)}")
        ttk.Label(config_frame, textvariable=self.workers_info_var, foreground="darkblue", font=('TkDefaultFont', 8)).grid(row=4, column=2, sticky=tk.W)
        workers_spin.bind('<FocusOut>', self.on_workers_changed)
        workers_spin.bind('<Return>', self.on_workers_changed)
        
        # Generate button
        self.generate_btn = ttk.Button(config_frame, text="Generate TE Matrix", 
                                      command=self.start_calculation, style="Accent.TButton")
        self.generate_btn.grid(row=5, column=0, columnspan=3, pady=(10, 0))
        
        # Progress bar
        self.progress_var = tk.StringVar(value="Ready")
        ttk.Label(config_frame, textvariable=self.progress_var).grid(row=6, column=0, columnspan=3, pady=(5, 0))
        self.progress_bar = ttk.Progressbar(config_frame, mode='indeterminate')
        self.progress_bar.grid(row=7, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(5, 0))
        
        # Variable selection frame
        var_frame = ttk.LabelFrame(self.te_tab, text="Variable Selection", padding="10")
        var_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 5))
        
        # Target variable with scrolling
        ttk.Label(var_frame, text="Target Variable:").grid(row=0, column=0, sticky=(tk.W, tk.N), padx=(0, 5))
        
        # Create scrollable frame for targets
        target_canvas = tk.Canvas(var_frame, height=200)
        target_scrollbar = ttk.Scrollbar(var_frame, orient="vertical", command=target_canvas.yview)
        self.target_frame = ttk.Frame(target_canvas)
        
        target_canvas.configure(yscrollcommand=target_scrollbar.set)
        target_canvas.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 5))
        target_scrollbar.grid(row=1, column=0, sticky=(tk.N, tk.S, tk.E), padx=(0, 5))
        
        target_canvas.create_window((0, 0), window=self.target_frame, anchor="nw")
        
        # Input variables with scrolling
        ttk.Label(var_frame, text="Input Variables:").grid(row=0, column=1, sticky=(tk.W, tk.N), padx=(5, 0))
        
        # Create scrollable frame for inputs
        input_canvas = tk.Canvas(var_frame, height=200)
        input_scrollbar = ttk.Scrollbar(var_frame, orient="vertical", command=input_canvas.yview)
        self.input_frame = ttk.Frame(input_canvas)
        
        input_canvas.configure(yscrollcommand=input_scrollbar.set)
        input_canvas.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(5, 0))
        input_scrollbar.grid(row=1, column=1, sticky=(tk.N, tk.S, tk.E), padx=(5, 0))
        
        input_canvas.create_window((0, 0), window=self.input_frame, anchor="nw")
        
        # Update scroll regions when frames change size
        def update_target_scroll(event):
            target_canvas.configure(scrollregion=target_canvas.bbox("all"))
        def update_input_scroll(event):
            input_canvas.configure(scrollregion=input_canvas.bbox("all"))
            
        self.target_frame.bind("<Configure>", update_target_scroll)
        self.input_frame.bind("<Configure>", update_input_scroll)
        
        # Update plot and save buttons
        button_frame = ttk.Frame(var_frame)
        button_frame.grid(row=2, column=0, columnspan=2, pady=(10, 0))
        
        self.update_btn = ttk.Button(button_frame, text="Update Plot", command=self.update_plot, state="disabled")
        self.update_btn.grid(row=0, column=0, padx=(0, 5))
        
        
        # Plot frame
        plot_frame = ttk.LabelFrame(self.te_tab, text="Transfer Entropy Plot", padding="5")
        plot_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(5, 0))
        
        # Matplotlib figure with interactive navigation
        self.fig = Figure(figsize=(10, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("Select variables and click 'Update Plot'")
        self.ax.set_xlabel("Time")
        self.ax.set_ylabel("Transfer Entropy (bits)")
        
        self.canvas = FigureCanvasTkAgg(self.fig, plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Add interactive navigation toolbar in a separate frame
        toolbar_frame = ttk.Frame(plot_frame)
        toolbar_frame.grid(row=1, column=0, sticky=(tk.W, tk.E))
        
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        self.toolbar.update()
        
        # Create output directory
        self.output_dir = Path(__file__).parent / 'output_plots'
        self.output_dir.mkdir(exist_ok=True)
        
        # Configure grid weights for TE tab
        self.te_tab.columnconfigure(1, weight=1)
        self.te_tab.rowconfigure(1, weight=1)
        var_frame.columnconfigure(0, weight=1)
        var_frame.columnconfigure(1, weight=1)
        var_frame.rowconfigure(1, weight=1)
        plot_frame.columnconfigure(0, weight=1)
        plot_frame.rowconfigure(0, weight=1)
        plot_frame.rowconfigure(1, weight=0)  # Toolbar row
    
    def create_mcmc_tab(self):
        """Create the Monte Carlo Analysis tab"""
        
        # Configuration inheritance frame
        config_frame = ttk.LabelFrame(self.mcmc_tab, text="Configuration (Inherited from TE Analysis)", padding="10")
        config_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Configuration display
        self.mcmc_config_text = tk.Text(config_frame, height=4, width=80, state="disabled", 
                                      wrap=tk.WORD, font=('TkDefaultFont', 9))
        self.mcmc_config_text.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=5, pady=5)
        config_frame.columnconfigure(0, weight=1)
        
        # Monte Carlo settings frame
        monte_carlo_frame = ttk.LabelFrame(self.mcmc_tab, text="Monte Carlo Settings", padding="10")
        monte_carlo_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Number of Monte Carlo iterations
        ttk.Label(monte_carlo_frame, text="Monte Carlo Samples:").grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        self.n_monte_carlo_var = tk.IntVar(value=1000)
        monte_carlo_spin = ttk.Spinbox(monte_carlo_frame, from_=100, to=10000, increment=100,
                                   textvariable=self.n_monte_carlo_var, width=10)
        monte_carlo_spin.grid(row=0, column=1, sticky=tk.W, padx=(0, 10))
        
        monte_carlo_info = ttk.Label(monte_carlo_frame, text="More samples = better CI, longer computation", 
                                 foreground="darkblue", font=('TkDefaultFont', 8))
        monte_carlo_info.grid(row=0, column=2, sticky=tk.W)
        
        # Confidence level (fixed at 95% for now)
        ttk.Label(monte_carlo_frame, text="Confidence Level:").grid(row=1, column=0, sticky=tk.W, padx=(0, 5))
        confidence_label = ttk.Label(monte_carlo_frame, text="95% (fixed)", foreground="darkgreen")
        confidence_label.grid(row=1, column=1, sticky=tk.W, padx=(0, 10))
        
        # Monte Carlo methodology (noise injection only)
        ttk.Label(monte_carlo_frame, text="Analysis Method:").grid(row=2, column=0, sticky=tk.W, padx=(0, 5))
        self.noise_injection_method_var = tk.StringVar(value="noise_injection")
        method_label = ttk.Label(monte_carlo_frame, text="Noise Injection", 
                               foreground="darkgreen", font=('TkDefaultFont', 10, 'bold'))
        method_label.grid(row=2, column=1, sticky=tk.W, padx=(0, 10))
        method_info = ttk.Label(monte_carlo_frame, text="Monte Carlo with controlled noise injection", 
                              foreground="darkgreen", font=('TkDefaultFont', 8))
        method_info.grid(row=2, column=2, sticky=tk.W)
        
        # Noise type selection (for noise injection)
        ttk.Label(monte_carlo_frame, text="Noise Type:").grid(row=3, column=0, sticky=tk.W, padx=(0, 5))
        self.noise_type_var = tk.StringVar(value="white")
        noise_combo = ttk.Combobox(monte_carlo_frame, textvariable=self.noise_type_var, width=15, state="readonly")
        noise_combo['values'] = ("white", "brown", "red")
        noise_combo.grid(row=3, column=1, sticky=tk.W, padx=(0, 10))
        noise_info = ttk.Label(monte_carlo_frame, text="White=independent, Brown=correlated, Red=1/f", 
                             foreground="darkblue", font=('TkDefaultFont', 8))
        noise_info.grid(row=3, column=2, sticky=tk.W)
        
        # Noise intensity
        ttk.Label(monte_carlo_frame, text="Noise Intensity:").grid(row=4, column=0, sticky=tk.W, padx=(0, 5))
        self.noise_intensity_var = tk.DoubleVar(value=0.1)
        intensity_spinbox = ttk.Spinbox(monte_carlo_frame, textvariable=self.noise_intensity_var, 
                                       from_=0.01, to=1.0, increment=0.01, width=12, format="%.2f")
        intensity_spinbox.grid(row=4, column=1, sticky=tk.W, padx=(0, 10))
        intensity_info = ttk.Label(monte_carlo_frame, text="Fraction of signal std dev (0.01-1.0)", 
                                 foreground="darkred", font=('TkDefaultFont', 8))
        intensity_info.grid(row=4, column=2, sticky=tk.W)
        
        # Plot layout option
        ttk.Label(monte_carlo_frame, text="Plot Layout:").grid(row=5, column=0, sticky=tk.W, padx=(0, 5))
        self.plot_layout_var = tk.StringVar(value="individual")
        layout_combo = ttk.Combobox(monte_carlo_frame, textvariable=self.plot_layout_var, width=15, state="readonly")
        layout_combo['values'] = ("individual", "overlapped")
        layout_combo.grid(row=5, column=1, sticky=tk.W, padx=(0, 10))
        layout_info = ttk.Label(monte_carlo_frame, text="Individual = separate subplots (recommended)", 
                              foreground="darkblue", font=('TkDefaultFont', 8))
        layout_info.grid(row=5, column=2, sticky=tk.W)
        
        # Calculate CI button
        self.calculate_ci_btn = ttk.Button(monte_carlo_frame, text="Calculate Confidence Intervals", 
                                         command=self.start_mcmc_calculation, state="disabled",
                                         style="Accent.TButton")
        self.calculate_ci_btn.grid(row=6, column=0, columnspan=3, pady=(10, 0))
        
        # Progress bar for MCMC
        self.mcmc_progress_var = tk.StringVar(value="Select variables on TE Analysis tab first")
        ttk.Label(monte_carlo_frame, textvariable=self.mcmc_progress_var).grid(row=7, column=0, columnspan=3, pady=(5, 0))
        self.mcmc_progress_bar = ttk.Progressbar(monte_carlo_frame, mode='determinate')
        self.mcmc_progress_bar.grid(row=8, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(5, 0))
        
        # Results frame with plot
        results_frame = ttk.LabelFrame(self.mcmc_tab, text="Confidence Interval Results", padding="5")
        results_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        
        # Matplotlib figure for CI plots
        self.mcmc_fig = Figure(figsize=(12, 8), dpi=100)
        self.mcmc_ax = self.mcmc_fig.add_subplot(111)
        self.mcmc_ax.set_title("Select variables and calculate confidence intervals")
        self.mcmc_ax.set_xlabel("Time")
        self.mcmc_ax.set_ylabel("Transfer Entropy (bits)")
        
        self.mcmc_canvas = FigureCanvasTkAgg(self.mcmc_fig, results_frame)
        self.mcmc_canvas.get_tk_widget().grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Navigation toolbar for MCMC plots
        mcmc_toolbar_frame = ttk.Frame(results_frame)
        mcmc_toolbar_frame.grid(row=1, column=0, sticky=(tk.W, tk.E))
        
        self.mcmc_toolbar = NavigationToolbar2Tk(self.mcmc_canvas, mcmc_toolbar_frame)
        self.mcmc_toolbar.update()
        
        # Save CI results button
        button_frame = ttk.Frame(results_frame)
        button_frame.grid(row=2, column=0, pady=(10, 0))
        
        self.save_ci_btn = ttk.Button(button_frame, text="Save CI Plot", 
                                    command=self.save_ci_plot, state="disabled")
        self.save_ci_btn.grid(row=0, column=0, padx=(0, 5))
        
        self.export_ci_btn = ttk.Button(button_frame, text="Export CI Data", 
                                      command=self.export_ci_data, state="disabled")
        self.export_ci_btn.grid(row=0, column=1, padx=(5, 0))
        
        # Configure grid weights for MCMC tab
        self.mcmc_tab.columnconfigure(0, weight=1)
        self.mcmc_tab.rowconfigure(2, weight=1)
        results_frame.columnconfigure(0, weight=1)
        results_frame.rowconfigure(0, weight=1)
        
    def load_available_files(self):
        """Load available data files"""
        csv_files = list(self.data_dir.glob('*.csv'))
        data_files = [f.name for f in csv_files]
        self.file_combo['values'] = data_files
        print(f"Found {len(data_files)} data files")
    
    def on_file_selected(self, event):
        """Handle file selection"""
        file_name = self.file_var.get()
        if not file_name:
            return
            
        # Simple file info based on frequency
        if '12h' in file_name:
            info = "12-hourly data (fastest calculation)"
        elif '6h' in file_name:
            info = "6-hourly data"
        elif '4h' in file_name:
            info = "4-hourly data"
        elif '1h' in file_name:
            info = "Hourly data (slowest calculation)"
        else:
            info = "Atmospheric time series data"
        self.file_info_var.set(info)
    
    def on_tau_changed(self, event):
        """Handle tau parameter change"""
        tau = self.tau_var.get()
        tau_descriptions = {
            0: "τ=0: Instantaneous TE (Y_t; X_t | Y_{t-1})",
            1: "τ=1: Traditional TE (Y_t; X_{t-1} | Y_{t-1})",
            2: "τ=2: 2-step lag TE (Y_t; X_{t-2} | Y_{t-1})",
            3: "τ=3: 3-step lag TE (Y_t; X_{t-3} | Y_{t-1})",
            6: "τ=6: 6-step lag TE (Y_t; X_{t-6} | Y_{t-1})",
            12: "τ=12: 12-step lag TE (Y_t; X_{t-12} | Y_{t-1})"
        }
        description = tau_descriptions.get(tau, f"τ={tau}: {tau}-step lag TE")
        self.tau_info_var.set(description)
    
    def on_workers_changed(self, event):
        """Handle number of workers parameter change"""
        n_workers = self.n_workers_var.get()
        max_cores = cpu_count()
        
        # Validate worker count
        if n_workers < 1:
            self.n_workers_var.set(1)
            n_workers = 1
        elif n_workers > max_cores:
            self.n_workers_var.set(max_cores)
            n_workers = max_cores
        
        # Update info label with performance guidance
        if n_workers == 1:
            info = f"Single-threaded (slowest)"
        elif n_workers <= max_cores - 2:
            info = f"Recommended range (leaves {max_cores - n_workers} cores for system)"
        elif n_workers == max_cores:
            info = f"Using all cores (may affect system responsiveness)"
        else:
            info = f"Cores available: {max_cores}"
        
        self.workers_info_var.set(info)
    
    def generate_configuration_hash(self, data_file: str, window_days: int, time_col: str, tau: int) -> str:
        """Generate unique hash for configuration to enable caching."""
        config_str = f"{data_file}_{window_days}days_{time_col}_tau{tau}"
        config_hash = hashlib.md5(config_str.encode()).hexdigest()[:12]
        return config_hash
    
    def check_cache_exists(self, config_hash: str) -> bool:
        """Check if cached results exist for configuration."""
        json_path = self.archive_dir / f"te_matrix_{config_hash}.json"
        return json_path.exists()
    
    def load_cached_results(self, config_hash: str) -> dict:
        """Load cached results from JSON file."""
        json_path = self.archive_dir / f"te_matrix_{config_hash}.json"
        with open(json_path, 'r') as f:
            results = json.load(f)
        return results
    
    def save_results_to_cache(self, results: dict, config_hash: str):
        """Save results to JSON cache file."""
        json_path = self.archive_dir / f"te_matrix_{config_hash}.json"
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
    
    def calculate_comprehensive_te_matrix(self, data_file: str, window_days: int, time_col: str, tau: int) -> dict:
        """
        Calculate comprehensive transfer entropy matrix for all variable combinations.
        
        Computes TE for all possible input→target variable pairs using rolling windows.
        Results are cached to avoid redundant calculations for identical configurations.
        
        Parameters
        ----------
        data_file : str
            Name of CSV data file in data directory
        window_days : int
            Size of rolling window in days
        time_col : str
            Name of time column in data
        tau : int
            Time lag parameter for TE calculation
            
        Returns
        -------
        dict
            Comprehensive results containing metadata, timestamps, and TE matrix
            with structure: {'metadata': {...}, 'timestamps': [...], 'te_matrix': {...}}
        """
        print(f"Starting comprehensive TE matrix calculation")
        print(f"Data file: {data_file}, Window: {window_days} days, τ={tau}")
        
        # Generate configuration hash
        config_hash = self.generate_configuration_hash(data_file, window_days, time_col, tau)
        
        # Check cache first
        if self.check_cache_exists(config_hash):
            print(f"Loading cached results for configuration {config_hash}")
            return self.load_cached_results(config_hash)
        
        # Load data
        data_path = self.data_dir / data_file
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")
        
        df = pd.read_csv(data_path)
        print(f"Loaded {len(df)} data points with {len(df.columns)} variables")
        
        # Convert time column to datetime
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.sort_values(time_col).reset_index(drop=True)
        
        # Get all numeric variables (excluding time column)
        all_variables = [col for col in df.columns 
                        if col != time_col and pd.api.types.is_numeric_dtype(df[col])]
        
        print(f"Found {len(all_variables)} variables")
        
        # Initialize rolling window TE calculator with tau parameter and user-configured worker count
        n_workers = self.n_workers_var.get()
        print(f"Using {n_workers} parallel workers for TE calculation")
        rw_te = TECalculator(n_cores=n_workers, window_days=window_days, tau=tau)
        
        # Calculate TE for all combinations
        start_time = time.time()
        results = rw_te.run_rolling_analysis(df, all_variables, all_variables, time_col)
        calculation_time = time.time() - start_time
        
        # Get window information for timestamps
        freq, window_points = rw_te.determine_data_frequency(df, time_col)
        window_centers, _ = rw_te.create_rolling_windows(df, window_points)
        timestamps = df[time_col].iloc[window_centers]
        
        # Organize comprehensive results
        comprehensive_results = {
            'metadata': {
                'data_file': data_file,
                'config_hash': config_hash,
                'window_days': window_days,
                'tau': tau,
                'time_column': time_col,
                'data_frequency': freq,
                'n_timepoints': len(window_centers),
                'n_variables': len(all_variables),
                'calculation_time': calculation_time,
                'generated_at': datetime.now().isoformat(),
                'all_variables': all_variables,
                'version': 'V1.0.0'
            },
            'timestamps': timestamps.dt.strftime('%Y-%m-%d %H:%M:%S').tolist(),
            'timestamps_iso': timestamps.dt.strftime('%Y-%m-%dT%H:%M:%S').tolist(),
            'te_matrix': {}
        }
        
        # Reorganize results into comprehensive matrix format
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
    
    def start_calculation(self):
        """Start TE calculation in background thread"""
        file_name = self.file_var.get()
        if not file_name:
            messagebox.showwarning("Warning", "Please select a data file")
            return
        
        # Disable button and show progress
        self.generate_btn.config(state="disabled")
        self.progress_bar.start()
        self.progress_var.set("Calculating transfer entropy matrix...")
        
        # Start calculation thread
        self.calculation_thread = threading.Thread(target=self.calculate_te_matrix)
        self.calculation_thread.daemon = True
        self.calculation_thread.start()
        
        # Check progress
        self.check_calculation_progress()
    
    def calculate_te_matrix(self):
        """Calculate TE matrix (runs in background thread)"""
        try:
            file_name = self.file_var.get()
            window_days = self.window_var.get()
            time_col = self.time_col_var.get()
            tau = self.tau_var.get()
            
            print(f"Starting TE calculation for {file_name}, {window_days}-day windows, τ={tau}")
            
            # Calculate comprehensive TE matrix with tau parameter
            self.current_data = self.calculate_comprehensive_te_matrix(
                file_name, window_days, time_col, tau
            )
            
            self.te_results = self.current_data['te_matrix']
            
            print("TE calculation completed successfully")
            
        except Exception as e:
            print(f"TE calculation failed: {e}")
            self.current_data = None
            self.te_results = None
    
    def check_calculation_progress(self):
        """Check if calculation is complete"""
        if self.calculation_thread and self.calculation_thread.is_alive():
            # Still calculating, check again in 1 second
            self.root.after(1000, self.check_calculation_progress)
        else:
            # Calculation finished
            self.progress_bar.stop()
            self.generate_btn.config(state="normal")
            
            if self.current_data:
                self.progress_var.set("TE calculation completed")
                self.populate_variable_selections()
                self.update_btn.config(state="normal")
                # Enable MCMC tab functionality
                self.calculate_ci_btn.config(state="normal")
                self.mcmc_progress_var.set("Ready for confidence interval analysis")
                self.update_mcmc_configuration_display()
                messagebox.showinfo("Success", "Transfer entropy calculation completed!")
            else:
                self.progress_var.set("TE calculation failed")
                messagebox.showerror("Error", "Transfer entropy calculation failed. Check console for details.")
    
    def populate_variable_selections(self):
        """Populate variable selection widgets"""
        if not self.te_results:
            return
        
        # Clear existing widgets
        for widget in self.target_frame.winfo_children():
            widget.destroy()
        for widget in self.input_frame.winfo_children():
            widget.destroy()
        
        # Get all variables
        all_variables = list(self.te_results.keys())
        
        print("Populating variable selections:")
        print(f"All target variables found: {all_variables}")
        
        # Debug: Show what's available for first target
        if all_variables:
            first_target = all_variables[0]
            print(f"Available inputs for {first_target}:")
            for key in self.te_results[first_target].keys():
                print(f"  • {key}")
        
        # Create target variable radio buttons
        self.target_var = tk.StringVar(value=all_variables[0])
        for i, var in enumerate(all_variables):
            rb = ttk.Radiobutton(self.target_frame, text=var, variable=self.target_var, 
                               value=var, command=self.on_target_changed)
            rb.grid(row=i, column=0, sticky=tk.W, pady=1)
        
        # Create input variable checkboxes - use ALL variables as potential inputs
        self.input_vars = {}
        for i, var in enumerate(all_variables):
            var_state = tk.BooleanVar()
            cb = ttk.Checkbutton(self.input_frame, text=var, variable=var_state)
            cb.grid(row=i, column=0, sticky=tk.W, pady=1)
            self.input_vars[var] = var_state
        
        # Initial target selection
        self.on_target_changed()
        
        print(f"Created variable selections for {len(all_variables)} variables")
    
    def on_target_changed(self):
        """Handle target variable change"""
        target = self.target_var.get()
        if not target or not self.te_results:
            return
        
        # Update available inputs for this target
        available_inputs = list(self.te_results[target].keys())
        
        # Enable/disable checkboxes based on availability
        for var_name, var_state in self.input_vars.items():
            input_key = f"{var_name}_to_{target}"
            if input_key in available_inputs:
                # This input is available for the selected target
                pass  # Keep checkbox enabled
            else:
                # This input is not available for the selected target
                var_state.set(False)  # Uncheck it
        
        print(f"Target changed to: {target} ({len(available_inputs)} available inputs)")
    
    def update_plot(self):
        """Update the TE plot"""
        if not self.te_results or not self.current_data:
            messagebox.showwarning("Warning", "No data available. Please generate TE matrix first.")
            return
        
        target = self.target_var.get()
        selected_inputs = [var for var, state in self.input_vars.items() if state.get()]
        
        if not selected_inputs:
            messagebox.showwarning("Warning", "Please select at least one input variable")
            return
        
        try:
            self.create_stacked_plot(target, selected_inputs)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to create plot: {e}")
            print(f"Plot creation error: {e}")
    
    def create_stacked_plot(self, target_var, input_vars):
        """Create stacked area plot"""
        self.ax.clear()
        
        # Get timestamps
        timestamps = pd.to_datetime(self.current_data['timestamps'])
        
        # Debug: Print available TE data for the target
        print(f"Preparing plot data for target: {target_var}")
        print(f"Available TE keys for {target_var}:")
        if target_var in self.te_results:
            for key in self.te_results[target_var].keys():
                print(f"  • {key}")
        else:
            print(f"Target {target_var} not found in results")
            return
        
        # Prepare data for stacking
        plot_data = {}
        
        # The TE data structure is: te_results[target_var][input_var] = te_values
        # So keys are just the input variable names, not "input_to_target" format
        for input_var in input_vars:
            te_values = None
            
            # Method 1: Direct key match (just the variable name)
            if input_var in self.te_results[target_var]:
                te_values = self.te_results[target_var][input_var]
                print(f"Found TE data: {input_var} -> {target_var}")
            else:
                print(f"No TE data found for input: {input_var}")
                continue
            
            # Skip self-loops (where input == target)
            if input_var == target_var:
                print(f"  Skipping self-loop: {input_var} → {target_var}")
                continue
            
            # Store the data
            plot_data[input_var] = te_values
        
        print(f"Plot data prepared: {len(plot_data)} variables")
        for var, values in plot_data.items():
            print(f"  • {var}: {len(values)} values, range [{np.min(values):.4f}, {np.max(values):.4f}]")
        
        if not plot_data:
            error_msg = f'No TE data found for selected variables.\n\nTarget: {target_var}\nInputs: {input_vars}\n\nCheck console for debugging info.'
            self.ax.text(0.5, 0.5, error_msg, 
                        transform=self.ax.transAxes, ha='center', va='center', fontsize=10)
            self.canvas.draw()
            return
        
        # Create stacked area plot
        colors = plt.cm.Set3(np.linspace(0, 1, len(plot_data)))
        
        # Stack the data
        bottom = np.zeros(len(timestamps))
        for i, (var_name, te_values) in enumerate(plot_data.items()):
            self.ax.fill_between(timestamps, bottom, bottom + np.array(te_values), 
                               label=var_name, color=colors[i], alpha=0.7)
            bottom += np.array(te_values)
        
        # Formatting with dataset name in title
        dataset_name = self.file_var.get()
        window_days = self.window_var.get()
        plot_title = f'Transfer Entropy Contributions to {target_var}\n({dataset_name}, {window_days}-day windows)'
        
        self.ax.set_title(plot_title, fontsize=12)
        self.ax.set_xlabel('Time', fontsize=11)
        self.ax.set_ylabel('Transfer Entropy (bits)', fontsize=11)
        self.ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
        self.ax.grid(True, alpha=0.3)
        
        # Rotate date labels
        self.fig.autofmt_xdate()
        
        # Tight layout
        self.fig.tight_layout()
        self.canvas.draw()
        
        print(f"Created stacked plot for {target_var} with {len(input_vars)} inputs")
    
    
    

    def start_mcmc_calculation(self):
        """Start MCMC confidence interval calculation in background thread"""
        if not self.te_results:
            messagebox.showerror("Error", "Please calculate TE matrix first on the TE Analysis tab")
            return
        
        # Get current configuration from TE analysis tab
        data_file = self.data_dir / self.file_var.get()
        window_days = self.window_var.get()
        time_col = self.time_col_var.get()
        tau = self.tau_var.get()
        n_monte_carlo_samples = self.n_monte_carlo_var.get()
        noise_injection_method = self.noise_injection_method_var.get()
        
        # Get selected variables from TE tab
        target_var = self.target_var.get() if hasattr(self, 'target_var') else None
        input_vars = [var for var, selected in self.input_vars.items() if selected.get()] if hasattr(self, 'input_vars') else []
        
        if not target_var:
            messagebox.showerror("Error", "Please select a target variable on the TE Analysis tab")
            return
        
        if not input_vars:
            messagebox.showerror("Error", "Please select input variables on the TE Analysis tab")
            return
        
        # Disable button and show progress
        self.calculate_ci_btn.config(state="disabled")
        self.mcmc_progress_bar.config(mode='indeterminate')
        self.mcmc_progress_bar.start()
        self.mcmc_progress_var.set("Starting Monte Carlo confidence interval calculation...")
        
        # Store Monte Carlo parameters for thread access
        self.noise_injection_method = noise_injection_method
        self.monte_carlo_params = {
            'data_file': str(data_file),
            'window_days': window_days,
            'time_col': time_col,
            'tau': tau,
            'target_var': target_var,
            'input_vars': input_vars,
            'n_monte_carlo_samples': n_monte_carlo_samples,
            'noise_type': self.noise_type_var.get(),
            'noise_intensity': self.noise_intensity_var.get(),
            'n_workers': self.n_workers_var.get()  # Add worker count to parameters
        }
        
        # Run calculation in daemon thread to allow multiprocessing (like main TE calculation)
        self.mcmc_calculation_thread = threading.Thread(target=self.calculate_mcmc_monte_carlo)
        self.mcmc_calculation_thread.daemon = True  # This allows child multiprocessing
        self.mcmc_calculation_thread.start()
        
        # Start monitoring the thread
        self.check_mcmc_calculation_progress()
    
    def calculate_mcmc_monte_carlo(self):
        """Calculate MCMC Monte Carlo confidence intervals (runs in background daemon thread)"""
        try:
            # Use Monte Carlo noise injection analyzer with user-configured worker count
            n_workers = self.monte_carlo_params['n_workers']
            print(f"Using {n_workers} parallel workers for Monte Carlo analysis")
            noise_analyzer = MCMCNoiseAnalyzer(confidence_level=0.95, n_cores=n_workers)
            method_name = "Monte Carlo Noise Injection"
            
            print(f"Starting {method_name} calculation...")
            
            # Progress callback for thread communication
            def progress_callback(message):
                try:
                    # Use root.after to safely update GUI from thread
                    self.root.after(0, lambda: self.mcmc_progress_var.set(message))
                except:
                    pass  # GUI might be destroyed
            
            progress_callback(f"Initializing {method_name}...")
            
            # Run Monte Carlo noise injection calculation with noise parameters
            results = noise_analyzer.calculate_noise_confidence_intervals(
                data_file=self.monte_carlo_params['data_file'],
                target_var=self.monte_carlo_params['target_var'],
                input_vars=self.monte_carlo_params['input_vars'],
                window_days=self.monte_carlo_params['window_days'],
                tau=self.monte_carlo_params['tau'],
                time_col=self.monte_carlo_params['time_col'],
                n_monte_carlo_samples=self.monte_carlo_params['n_monte_carlo_samples'],
                noise_type=self.monte_carlo_params['noise_type'],
                noise_intensity=self.monte_carlo_params['noise_intensity'],
                progress_callback=progress_callback
            )
            
            # Store results
            self.mcmc_results = results
            print("MCMC Monte Carlo calculation completed successfully")
            
        except Exception as e:
            error_msg = f"MCMC calculation failed: {str(e)}"
            print(f"Error: {error_msg}")
            self.mcmc_results = None
            self.mcmc_error_message = error_msg
    
    def check_mcmc_calculation_progress(self):
        """Check if MCMC calculation is complete (similar to main TE calculation)"""
        if self.mcmc_calculation_thread and self.mcmc_calculation_thread.is_alive():
            # Still calculating, check again in 1 second
            self.root.after(1000, self.check_mcmc_calculation_progress)
        else:
            # Calculation finished
            self.mcmc_progress_bar.stop()
            self.calculate_ci_btn.config(state="normal")
            
            if hasattr(self, 'mcmc_results') and self.mcmc_results:
                self.mcmc_progress_var.set("MCMC calculation completed")
                self.mcmc_calculation_complete()
            else:
                error_msg = getattr(self, 'mcmc_error_message', "MCMC calculation failed")
                self.mcmc_progress_var.set("MCMC calculation failed")
                self.mcmc_calculation_error(error_msg)
    
    def mcmc_calculation_complete(self):
        """Handle successful MCMC calculation completion"""
        self.mcmc_progress_bar.stop()
        self.mcmc_progress_bar.config(mode='determinate')
        self.mcmc_progress_var.set("Monte Carlo confidence intervals calculated successfully!")
        
        # Enable buttons
        self.calculate_ci_btn.config(state="normal")
        self.save_ci_btn.config(state="normal")
        self.export_ci_btn.config(state="normal")
        
        # Update plot
        self.update_mcmc_plot()
        
        print("MCMC confidence interval calculation completed")
    
    def mcmc_calculation_error(self, error_message):
        """Handle MCMC calculation error"""
        self.mcmc_progress_bar.stop()
        self.mcmc_progress_var.set("MCMC calculation failed")
        self.calculate_ci_btn.config(state="normal")
        messagebox.showerror("MCMC Error", error_message)
    
    def update_mcmc_plot(self):
        """Update MCMC confidence interval plot with individual or overlapped layout"""
        if not self.mcmc_results:
            return
        
        # Clear the figure completely
        self.mcmc_fig.clear()
        
        # Extract CI time series data using the noise analyzer
        try:
            # Determine which analyzer was used based on metadata
            method = self.mcmc_results.get('metadata', {}).get('method', 'unknown')
            
            # Use Monte Carlo noise analyzer (only method available)
            noise_analyzer = MCMCNoiseAnalyzer()
            
            ci_time_series = noise_analyzer.extract_ci_time_series(self.mcmc_results)
        except Exception as e:
            print(f"Error extracting CI time series: {e}")
            ci_time_series = {}
        
        if not ci_time_series:
            ax = self.mcmc_fig.add_subplot(111)
            ax.text(0.5, 0.5, 'No confidence interval data available', 
                   horizontalalignment='center', verticalalignment='center', 
                   transform=ax.transAxes, fontsize=12)
            self.mcmc_canvas.draw()
            return
        
        # Get layout preference
        layout = self.plot_layout_var.get()
        n_relationships = len(ci_time_series)
        
        # Create time axis (approximate - based on TE results length)
        target_var = list(self.mcmc_results.keys())[0] if self.mcmc_results else None
        if not target_var or target_var == 'metadata':
            return
            
        first_input = list(self.mcmc_results[target_var].keys())[0]
        n_points = len(self.mcmc_results[target_var][first_input]['time_series_ci'])
        time_axis = np.arange(n_points)
        
        if layout == "individual":
            # Individual subplots - much clearer visualization
            n_cols = min(2, n_relationships)  # Maximum 2 columns
            n_rows = int(np.ceil(n_relationships / n_cols))
            
            for i, (relationship, df) in enumerate(ci_time_series.items()):
                if len(df) != len(time_axis):
                    continue  # Skip if lengths don't match
                
                ax = self.mcmc_fig.add_subplot(n_rows, n_cols, i + 1)
                
                # Extract relationship name for title
                relationship_name = df['relationship'].iloc[0] if 'relationship' in df.columns else relationship
                
                # Plot original TE line (blue)
                ax.plot(time_axis, df['original_te'], color='#1f77b4', linewidth=2, 
                       label='Transfer Entropy', zorder=3)
                
                # Plot confidence envelope (light blue fill)
                ax.fill_between(time_axis, df['lower_ci'], df['upper_ci'], 
                               color='#1f77b4', alpha=0.2, label='95% Confidence Interval', zorder=1)
                
                # Plot CI bounds as dashed lines
                ax.plot(time_axis, df['lower_ci'], color='#1f77b4', linestyle='--', 
                       alpha=0.6, linewidth=1, zorder=2)
                ax.plot(time_axis, df['upper_ci'], color='#1f77b4', linestyle='--', 
                       alpha=0.6, linewidth=1, zorder=2)
                
                ax.set_title(f"{relationship_name}", fontsize=10, pad=10)
                ax.set_xlabel("Time Points", fontsize=9)
                ax.set_ylabel("TE (bits)", fontsize=9)
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)
                
                # Improve subplot spacing
                ax.tick_params(labelsize=8)
            
            # Adjust layout to prevent overlap
            self.mcmc_fig.tight_layout(pad=2.0)
            
            # Add methodology info to title
            method_info = "Monte Carlo Noise Injection V1.0.0"
            self.mcmc_fig.suptitle(f"Transfer Entropy with 95% Confidence Intervals ({method_info})", 
                                  fontsize=12, y=0.98)
            
        else:
            # Overlapped plot (original behavior)
            ax = self.mcmc_fig.add_subplot(111)
            colors = plt.cm.tab10(np.linspace(0, 1, len(ci_time_series)))
            
            for i, (relationship, df) in enumerate(ci_time_series.items()):
                if len(df) != len(time_axis):
                    continue  # Skip if lengths don't match
                
                color = colors[i]
                label = df['relationship'].iloc[0] if 'relationship' in df.columns else relationship
                
                # Plot original TE line
                ax.plot(time_axis, df['original_te'], color=color, linewidth=2, label=label)
                
                # Plot confidence envelope
                ax.fill_between(time_axis, df['lower_ci'], df['upper_ci'], 
                               color=color, alpha=0.3, label=f'{label} 95% CI')
            
            # Add methodology info to title
            method_info = "Monte Carlo Noise Injection V1.0.0"
            ax.set_title(f"Transfer Entropy with 95% Confidence Intervals ({method_info})")
            ax.set_xlabel("Time Points")
            ax.set_ylabel("Transfer Entropy (bits)")
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        self.mcmc_canvas.draw()
        print(f"MCMC confidence interval plot updated ({layout} layout)")
    
    def save_ci_plot(self):
        """Save confidence interval plot"""
        if not self.mcmc_results:
            messagebox.showwarning("Warning", "No confidence interval results to save")
            return
        
        # Generate filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target_var = list(self.mcmc_results.keys())[0] if self.mcmc_results else "unknown"
        if target_var == 'metadata':
            target_var = self.mcmc_results.get('metadata', {}).get('target_var', 'unknown')
        
        filename = f"MCMC_CI_{target_var}_{timestamp}.png"
        filepath = self.output_dir / filename
        
        try:
            self.mcmc_fig.savefig(filepath, dpi=300, bbox_inches='tight')
            messagebox.showinfo("Success", f"Confidence interval plot saved:\n{filename}")
            print(f"CI plot saved: {filepath}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save plot: {str(e)}")
    
    def export_ci_data(self):
        """Export confidence interval data to CSV"""
        if not self.mcmc_results:
            messagebox.showwarning("Warning", "No confidence interval results to export")
            return
        
        try:
            # Extract time series data using the Monte Carlo noise analyzer
            method = self.mcmc_results.get('metadata', {}).get('method', 'unknown')
            
            # Use Monte Carlo noise analyzer (only method available)
            noise_analyzer = MCMCNoiseAnalyzer()
            
            ci_time_series = noise_analyzer.extract_ci_time_series(self.mcmc_results)
            
            if not ci_time_series:
                messagebox.showwarning("Warning", "No confidence interval data available for export")
                return
            
            # Combine all relationships into one DataFrame
            export_data = []
            for relationship, df in ci_time_series.items():
                df_copy = df.copy()
                df_copy['relationship_key'] = relationship
                export_data.append(df_copy)
            
            combined_df = pd.concat(export_data, ignore_index=True)
            
            # Generate filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            target_var = self.mcmc_results.get('metadata', {}).get('target_var', 'unknown')
            filename = f"MCMC_CI_data_{target_var}_{timestamp}.csv"
            filepath = self.output_dir / filename
            
            # Save to CSV
            combined_df.to_csv(filepath, index=False)
            
            messagebox.showinfo("Success", f"Confidence interval data exported:\n{filename}")
            print(f"CI data exported: {filepath}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to export data: {str(e)}")
    
    def update_mcmc_configuration_display(self):
        """Update the MCMC configuration display with current settings"""
        if not hasattr(self, 'mcmc_config_text'):
            return
            
        config_text = f"""Current Configuration for Monte Carlo Analysis:
Data File: {self.file_var.get()}
Window Size: {self.window_var.get()} days
Time Column: {self.time_col_var.get()}
Time Lag (τ): {self.tau_var.get()}
Parallel Workers: {self.n_workers_var.get()}

Target Variable: {self.target_var.get() if hasattr(self, 'target_var') else 'Not selected'}
Selected Input Variables: {len([var for var, selected in self.input_vars.items() if selected.get()]) if hasattr(self, 'input_vars') else 0} variables selected

Ready to calculate confidence intervals using Monte Carlo noise injection."""

        self.mcmc_config_text.config(state="normal")
        self.mcmc_config_text.delete(1.0, tk.END)
        self.mcmc_config_text.insert(1.0, config_text)
        self.mcmc_config_text.config(state="disabled")


def main():
    """Main function"""
    print("Starting Transfer Entropy Visualization V1.0.0")
    
    # Check if data directory exists
    data_dir = Path('./data')
    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        print("Please check the path and try again.")
        return
    
    # Create and run GUI
    root = tk.Tk()
    app = TEMainApplication(root)
    
    print("GUI initialized successfully")
    print("Ready to use!")
    
    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("Application closed by user")
    except Exception as e:
        print(f"Application error: {e}")


if __name__ == "__main__":
    main()