# 7in1_cropx

Reconstructing High-End Soil Sensor Measurements from a Low-Cost 7-in-1 Device Using Machine Learning

## Overview

This repository contains the code used in the study:

**"Reconstructing High-End Soil Sensor Measurements from a Low-Cost 7-in-1 Device in Hass Avocado Orchards Using Random Forest."**

The objective of the project is to evaluate whether measurements from a low-cost **7-in-1 soil sensor** contain sufficient information to reconstruct measurements obtained from a **high-end CropX probe**, specifically:

- Volumetric Water Content (VWC)
- Pore Water Electrical Conductivity (ECpw)

The reconstruction is performed using machine learning models trained on field data collected in a **tropical Hass avocado orchard in Colombia**.

---

# Repository Structure
```
7en1_cropx
│
├── data
│   ├── raw           # Raw sensor data (CropX and 7-in-1)
│   └── processed     # Cleaned and merged datasets
│
├── src               # Core source code
│   ├── analysis      # Statistical and correlation analysis
│   ├── features      # Feature selection methods
│   ├── models        # ML model training
│   └── visualization # Plotting utilities
│
├── scripts           # Reproducible pipeline scripts
│
├── outputs
│   ├── figures       # Generated figures for paper
│   └── tables        # Result tables
│
└── README.md
```

---

# Dataset Description

The dataset combines measurements from two sensing systems:

### 7-in-1 Soil Sensor
Measured variables include:

- Soil moisture
- Soil temperature
- Soil electrical conductivity
- Soil pH
- Nitrogen
- Phosphorus
- Potassium

Measurements are available at three depths:

- 20 cm
- 40 cm
- 60 cm

### CropX Sensor

Target variables reconstructed in this study:

- Volumetric Water Content (VWC)
- Pore Water Electrical Conductivity (ECpw)

Depths:

- 20 cm
- 41 cm
- 66 cm

---

# Machine Learning Models

The following regression models were evaluated:

- Multiple Linear Regression
- Random Forest
- XGBoost
- Multilayer Perceptron (MLP)

Random Forest achieved the best performance across all targets.

---

# Performance Metrics

Model performance was evaluated using:

- Coefficient of determination (R²)
- Root Mean Square Error (RMSE)
- Mean Absolute Error (MAE)

Out-of-bag validation and multi-seed stability analysis were also performed.

---

# Reproducibility

All scripts required to reproduce the analysis are included in this repository.

Typical workflow:

1. Merge raw datasets
2. Perform exploratory analysis
3. Compute correlation matrices
4. Train machine learning models
5. Generate figures and tables used in the manuscript

---

# Requirements

Python version used:


---

# Dataset Description

The dataset combines measurements from two sensing systems:

### 7-in-1 Soil Sensor
Measured variables include:

- Soil moisture
- Soil temperature
- Soil electrical conductivity
- Soil pH
- Nitrogen
- Phosphorus
- Potassium

Measurements are available at three depths:

- 20 cm
- 40 cm
- 60 cm

### CropX Sensor

Target variables reconstructed in this study:

- Volumetric Water Content (VWC)
- Pore Water Electrical Conductivity (ECpw)

Depths:

- 20 cm
- 41 cm
- 66 cm

---

# Machine Learning Models

The following regression models were evaluated:

- Multiple Linear Regression
- Random Forest
- XGBoost
- Multilayer Perceptron (MLP)

Random Forest achieved the best performance across all targets.

---

# Performance Metrics

Model performance was evaluated using:

- Coefficient of determination (R²)
- Root Mean Square Error (RMSE)
- Mean Absolute Error (MAE)

Out-of-bag validation and multi-seed stability analysis were also performed.

---

# Reproducibility

All scripts required to reproduce the analysis are included in this repository.

Typical workflow:

1. Merge raw datasets
2. Perform exploratory analysis
3. Compute correlation matrices
4. Train machine learning models
5. Generate figures and tables used in the manuscript

---

# Requirements

Python version used: 
Python 3.10+

Main libraries: 

pandas
numpy
scikit-learn
matplotlib
seaborn
joblib

Install dependencies with:

pip install -r requirements.txt


---

# Citation

If you use this repository in your research, please cite the associated paper:

Parra Barragán, A.F.; Múnera Ramírez, D.A.; Gaviria Gómez, N.
Reconstructing High-End Soil Sensor Measurements from a Low-Cost 7-in-1 Device in Hass Avocado Orchards Using Random Forest.

---

# License

This project is released for academic and research purposes.



