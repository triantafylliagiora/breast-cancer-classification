# Breast Cancer Classification using Machine Learning

A comprehensive machine learning project for classifying breast tumors as benign or malignant using the Wisconsin Diagnostic Breast Cancer Dataset. This project was completed as part of a master's level course in machine learning.

## Project Overview

This project implements and compares multiple machine learning models to accurately diagnose breast cancer from fine needle aspiration (FNA) biopsy images. The goal is to develop a reliable classification system that can assist medical professionals in early cancer detection.

**Best Model Performance:**
- **Voting Ensemble**: 99.12% Accuracy, 98.81% Balanced Accuracy, 99.89% ROC-AUC

## Key Features

- **Comprehensive EDA**: Detailed exploratory data analysis with visualizations
- **Multiple Models**: Logistic Regression, Random Forest, Gradient Boosting
- **Imbalance Handling**: SMOTE, undersampling, and class weighting techniques
- **Hyperparameter Tuning**: Grid search optimization for best performance
- **Ensemble Methods**: Soft voting classifier combining all models
- **Clinical Metrics**: Sensitivity, specificity, and false negative analysis

## Dataset

**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic))

- **Samples**: 569 patients
- **Features**: 30 numeric features (mean, SE, and worst values for 10 nuclear characteristics)
- **Target**: Malignant (M) or Benign (B)
- **Class Distribution**: 62.7% Benign, 37.3% Malignant

## Getting Started

### Prerequisites

- Python 3.8+
- pip package manager

### Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/breast-cancer-classification.git
cd breast-cancer-classification
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Launch Jupyter Notebook:
```bash
jupyter notebook breast_cancer_classification.ipynb
```

## Project Structure

```
├── breast_cancer_classification.ipynb  # Main analysis notebook (cleaned)
├── CO2_project.ipynb                  # Original notebook (legacy)
├── requirements.txt                    # Python dependencies
└── README.md                          # Project documentation
```

## 🔬 Methodology

1. **Data Preprocessing**
   - Label encoding
   - Train-test split (80/20, stratified)
   - Feature scaling (for Logistic Regression)

2. **Exploratory Data Analysis**
   - Class distribution analysis
   - Feature correlation heatmaps
   - Distribution plots for key predictors

3. **Model Development**
   - Baseline: Logistic Regression
   - Model 1: Random Forest Classifier
   - Model 2: Gradient Boosting Classifier
   - Final: Voting Ensemble (Soft Voting)

4. **Imbalance Handling**
   - SMOTE (Synthetic Minority Over-sampling)
   - Random Undersampling
   - Class Weight Balancing

5. **Hyperparameter Optimization**
   - Grid Search with 5-fold cross-validation
   - Balanced accuracy as scoring metric

6. **Model Evaluation**
   - Confusion matrices
   - ROC curves
   - Learning curves
   - Clinical performance metrics

## 📈 Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression + SMOTE | 97.37% | 95.24% | 95.24% | 95.24% | 99.71% |
| Random Forest (Tuned) | 98.25% | 100.00% | 95.24% | 97.56% | 99.65% |
| Gradient Boosting + SMOTE | 98.25% | 97.56% | 95.24% | 96.39% | 99.94% |
| **Voting Ensemble** | **99.12%** | **100.00%** | **97.62%** | **98.80%** | **99.89%** |

## Clinical Considerations

- The Voting Ensemble achieved **1 false negative** out of 42 malignant cases (2.38% miss rate)
- While metrics are excellent, this demonstrates that no model is perfect
- Recommended use: **Decision support tool** alongside expert clinical judgment
- High cost of false negatives in medical diagnosis requires careful threshold tuning

## Technologies Used

- **Python 3.8+**
- **pandas**: Data manipulation
- **NumPy**: Numerical computing
- **scikit-learn**: Machine learning models
- **imbalanced-learn**: Handling class imbalance
- **matplotlib & seaborn**: Data visualization
- **Jupyter Notebook**: Interactive development

## Authors

- **Jesus Esteban**
- **Triantafyllia Giora**

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- UCI Machine Learning Repository for providing the dataset
- Wolberg et al. (1995) for the original research
- Course instructors and peers for valuable feedback


