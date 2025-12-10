# Setup Instructions for Network Intrusion Detection Project

## Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

## Installation Steps

### Option 1: Install using requirements.txt (Recommended)

Open a terminal/command prompt in this directory and run:

```bash
pip install -r requirements.txt
```

### Option 2: Install packages individually

If you prefer to install packages one by one:

```bash
# Core libraries
pip install pandas numpy matplotlib seaborn

# Machine Learning
pip install scikit-learn

# Deep Learning
pip install tensorflow

# Explainability
pip install shap lime

# Utilities
pip install jupyter openpyxl
```

### Option 3: Using Anaconda/Conda

If you're using Anaconda:

```bash
# Create a new environment (optional but recommended)
conda create -n intrusion-detection python=3.9
conda activate intrusion-detection

# Install packages
conda install pandas numpy matplotlib seaborn scikit-learn jupyter
pip install tensorflow shap lime openpyxl
```

## Verify Installation

After installation, verify that all packages are installed correctly:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
import tensorflow as tf
import shap
import lime
print("All packages imported successfully!")
```

## Troubleshooting

### TensorFlow Installation Issues
If you encounter issues with TensorFlow:
- For Windows/Linux (CPU only): `pip install tensorflow-cpu`
- For specific version: `pip install tensorflow==2.10.0`

### SHAP Installation Issues
If SHAP fails to install:
```bash
pip install --upgrade pip
pip install shap --no-cache-dir
```

### Permission Errors
If you get permission errors, try:
```bash
pip install -r requirements.txt --user
```

## Running the Notebook

Once all packages are installed:

1. Open Jupyter Notebook:
   ```bash
   jupyter notebook
   ```

2. Navigate to `network_intrusion_detection_complete.ipynb`

3. Select the correct Python kernel (if using a virtual environment)

4. Run all cells!

## Notes

- The notebook requires the dataset file `UNSW-NB15_4.xlsx` to be in the same directory
- Expected Python version: 3.8-3.11 (3.9 recommended)
- Estimated installation time: 5-15 minutes depending on your internet connection
- Estimated disk space required: ~2-3 GB
