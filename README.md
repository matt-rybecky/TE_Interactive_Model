# Transfer Entropy Visualization V1.0.0

A desktop application for calculating and visualizing transfer entropy in atmospheric time series data with Monte Carlo uncertainty quantification and configurable parallel processing.

## Quick Start

```bash
# Clone the repository
git clone <repository-url>
cd interactive_te_visualization

# Clone the required NPEET library
git clone https://github.com/gregversteeg/NPEET.git

# Install dependencies
pip install -r requirements.txt

# Run the application
python3 TE_Main.py
```

## Prerequisites

- Python 3.8 or higher
- 8+ GB RAM (16+ GB recommended for large datasets)
- Multi-core processor (optimized for 8+ cores)

## Overview

This application implements transfer entropy analysis for numeric time series data sets, quantifying directed information flow between variables using the formula `TE(X→Y) = I(Y_t; X_{t-τ} | Y_{t-τ})`. The system provides confidence intervals through Monte Carlo noise injection methods.

## Core Features

**Transfer Entropy Analysis**: The main interface calculates TE matrices for all variable combinations using rolling windows. Users configure data files, window sizes (1-365 days), time lag parameters τ (0,1,2,3,6,12), and parallel worker count for processing optimization. The system automatically detects data frequency (1h, 4h, 6h, 12h intervals) and creates stacked area plots showing TE contributions from multiple inputs to a target variable over time.

**Monte Carlo Confidence Intervals**: The secondary interface provides uncertainty quantification using noise injection. Three noise types are available: white (independent), brown (random walk), and red (1/f). The method adds controlled noise `X_noisy = X_original + α × σ_X × noise` where α controls intensity (0.01-1.0) and generates 95% confidence intervals through configurable Monte Carlo sampling (100-10000 samples).

**Parallel Processing**: Both TE calculation and Monte Carlo analysis support user-configurable parallel worker counts. The interface displays available CPU cores and provides guidance on optimal worker selection.

**Caching**: Results are cached using MD5 configuration hashing, enabling instant reload of identical analyses. The system stores complete TE matrices in both JSON and CSV formats in the `./archive/` directory, significantly reducing computation time for repeated analyses.

## Data Requirements

Input data must be CSV files placed in `./data/` with a column named "time" containing datetime values and numeric columns for all analysis variables. The system supports any well structured time series data sets.

## Implementation

The application uses a modular architecture with `TE_Calculator.py` handling core transfer entropy computations via the KSG estimator from the bundled NPEET library, `MCMC_Analysis.py` implementing Monte Carlo noise injection methods, `TE_Cache.py` managing result storage, `TE_Plotting.py` creating the plots for both tabs, and `TE_Main.py` controlling the GUI and handling inputs to the model.

Parallel processing is implemented using Python's multiprocessing.Pool with configurable worker counts. The system automatically optimizes memory usage through chunked processing and maintains scientific rigor by using daemon threads for GUI background tasks while allowing child multiprocessing for computational workloads.

## Performance

Computation times scale with dataset complexity: small datasets (4 variables) process in 30-60 seconds, medium datasets (8 variables) in 1-2 minutes, and large datasets (55 variables) in 5-10 minutes on 16-core systems. Monte Carlo analysis typically requires 2-5x longer than base calculations per input-target pair. The application is optimized for systems with 8+ GB RAM and multi-core processors, with automatic core detection and recommended worker count suggestions.

## Output Formats

The application generates high-resolution PNG visualizations saved to `./output_plots/`, comprehensive CSV data exports with time series and confidence intervals, and cached JSON results for efficient reloading. All outputs include metadata preservation.

## Dependencies and Citations

This software builds upon several key libraries and implementations:

### NPEET Library
This application depends on the NPEET (Non-parametric Entropy Estimation Toolbox) library for transfer entropy calculations. NPEET must be cloned separately into the project directory:

- **Repository**: https://github.com/gregversteeg/NPEET
- **Author**: Greg Ver Steeg  
- **License**: MIT License
- **Installation**: `git clone https://github.com/gregversteeg/NPEET.git` (in project directory)
- **Citation**: 
  ```
  @article{kraskov_estimating_2004,
    title={Estimating mutual information},
    author={Kraskov, Alexander and St{\"o}gbauer, Harald and Grassberger, Peter},
    journal={Physical review E},
    volume={69},
    number={6},
    pages={066138},
    year={2004},
    publisher={APS}
  }
  ```

## File Structure

```
interactive_te_visualization/
├── LICENSE                    # MIT License for this project
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── .gitignore                # Git ignore patterns
│
├── TE_Main.py                # Main GUI application
├── TE_Calculator.py          # Core transfer entropy calculations
├── TE_Cache.py               # Results caching system
├── TE_Plotting.py            # Visualization utilities
├── MCMC_Analysis.py          # Monte Carlo uncertainty analysis
├── TE_Run_App.py             # Simple launcher script
│
├── NPEET/                    # NPEET library (clone separately)
│   ├── LICENSE.md            # NPEET MIT License
│   ├── README.md             # NPEET documentation
│   ├── npeet/                # Core NPEET modules
│   └── npeet_doc.pdf         # Technical documentation
│
├── data/                     # Input data directory (create manually)
├── archive/                  # Cached results (auto-generated)
└── output_plots/             # Saved plots (auto-generated)
```

## Getting Started

### 1. Prepare Your Data

Create a `data/` directory and place your CSV files there. Data format requirements:

- CSV format with comma delimiters
- Column named "time" containing datetime values
- Numeric columns for all analysis variables
- Regular time intervals (1h, 4h, 6h, or 12h)
- Minimum 60 days of data recommended

Example data structure:
```csv
time,Temperature,Humidity,Delta_O18,Delta_D,Wind_Speed
2023-01-01 00:00:00,15.2,65.3,-8.45,-58.2,3.4
2023-01-01 01:00:00,15.1,66.1,-8.52,-58.8,3.1
...
```

### 2. Launch the Application

```bash
python3 TE_Main.py
```

### 3. Configure Analysis

1. Select your data file from the dropdown
2. Set analysis parameters:
   - Window size (default: 30 days)
   - Time lag τ (default: 0)
   - Number of parallel workers
3. Click "Generate TE Matrix" and wait for calculation

### 4. Visualize Results

1. Select target variable (radio buttons)
2. Select input variables (checkboxes) 
3. Click "Update Plot" for interactive visualization
4. Use matplotlib toolbar for zoom/pan
5. Save high-resolution plots

### 5. Monte Carlo Analysis (Optional)

Switch to the "Monte Carlo Analysis" tab for uncertainty quantification:
1. Configure noise parameters
2. Set number of Monte Carlo samples
3. Generate confidence intervals

## Troubleshooting

### Common Issues

1. **ImportError: No module named 'sklearn'**
   ```bash
   pip install scikit-learn
   ```

2. **"No data available for selected variables"**
   - Ensure time column is named "time" (not "timestamp")
   - Check data file format and numeric columns

3. **Memory errors with large datasets**
   - Use smaller datasets initially
   - Increase system RAM
   - Reduce number of parallel workers

4. **Slow calculations**
   - Expected for large datasets (55 variables = 5-10 minutes)
   - Use fewer variables for testing
   - Monitor progress in console output

### Performance Guidelines

- **Small datasets** (4 variables): 30-60 seconds
- **Medium datasets** (8 variables): 1-2 minutes  
- **Large datasets** (55 variables): 5-10 minutes
- **Monte Carlo analysis**: 2-5x longer than base calculations

## Contributing

This is research software developed for atmospheric science applications. For questions, issues, or contributions:

1. Check existing documentation
2. Test with small datasets first
3. Provide detailed error messages
4. Include system specifications

## License and Citation

### This Software
```
MIT License - Copyright (c) 2025 Matthew Rybecky
```

### When Using This Software
Please cite this software and the underlying NPEET library:

```bibtex
@software{rybecky_te_viz_2025,
  author = {Rybecky, Matthew},
  title = {Interactive Transfer Entropy Visualization for Time Series Data Sets},
  year = {2025},
  version = {1.0.0},
  url = {<repository-url>}
}

@article{kraskov_estimating_2004,
  title={Estimating mutual information},
  author={Kraskov, Alexander and St{\"o}gbauer, Harald and Grassberger, Peter},
  journal={Physical review E},
  volume={69},
  number={6},
  pages={066138},
  year={2004},
  publisher={APS}
}
```

---

**Version**: V1.0.0 | **Author**: Matthew Rybecky | **License**: MIT
