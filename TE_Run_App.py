#!/usr/bin/env python3
"""
Transfer Entropy Application Launcher V1.0.0
"""

import sys
import subprocess
from pathlib import Path

def main():
    print("Starting Transfer Entropy Visualization V1.0.0")
    print("=" * 60)
    
    # Check if the main script exists
    script_path = Path(__file__).parent / 'TE_Main.py'
    
    if not script_path.exists():
        print("Transfer Entropy main script not found")
        return 1
    
    try:
        # Run the main application
        subprocess.run([sys.executable, str(script_path)], check=True)
        
    except subprocess.CalledProcessError as e:
        print(f"Application failed to start: {e}")
        return 1
    except KeyboardInterrupt:
        print("Application closed by user")
        return 0
    except Exception as e:
        print(f"Unexpected error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())