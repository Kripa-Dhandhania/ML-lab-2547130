# Diabetes Risk Prediction Using Ensemble Machine Learning

## 1. Project Overview

This project develops an ensemble machine learning solution for early diabetes-risk prediction. The objective is to compare a baseline model with bagging, boosting, and heterogeneous stacking approaches.

### Models evaluated

1. Decision Tree — baseline
2. Random Forest — bagging ensemble
3. XGBoost — boosting ensemble
4. Stacking Classifier — heterogeneous ensemble

# 2. Problem Statement

Diabetes is a major non-communicable disease where early identification of individuals at increased risk can support timely screening and preventive intervention.

The goal of this project is to develop a machine learning model that predicts the target diabetes outcome from available demographic, physiological, and health-related features.

The model is intended as a decision-support/screening system rather than an autonomous medical diagnostic system.

# 3. Dataset

The project uses a diabetes-related tabular dataset containing demographic and health-related attributes.

The unit of analysis is an individual record, where each row represents one observation and the target variable represents the diabetes outcome.

### Dataset citation

**Dataset:** Diabetes Dataset  
**Source:** Kaggle  
**Dataset URL:** (https://www.kaggle.com/datasets/mragpavank/diabetes)
Used Reference: Smith, J. W., Everhart, J. E., Dickson, W. C., Knowler, W. C., & Johannes, R. S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. Proceedings of the Symposium on Computer Applications and Medical Care, 261–265.

# 4. Requirements

The project was developed using Python 3.10+.

Required libraries:

pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, shap
Install the dependencies using:

pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap jupyter

## Step 5— Add the dataset

Download the dataset.

# 6. Data Wrangling and Preprocessing

The preprocessing workflow was designed to prevent data leakage.

The data was separated into training, validation, and testing subsets before final model evaluation.

The preprocessing transformations are fitted using training data and then applied to validation and test data.

The test set remains untouched until final evaluation.


# 7. Missing Values
Numerical missing values were handled using a training-data-fitted imputation strategy such as median imputation. 
Categorical missing values were handled using an appropriate categorical imputation strategy.

# 8. Feature Engineering and Preprocessing

The preprocessing pipeline separates numerical and categorical variables.


# 9. Class Imbalance

The target distribution was inspected before model training.

Class imbalance was considered during model development using appropriate techniques such as class weighting and/or resampling where applicable.

# 10. Train, Validation and Test Strategy

The dataset was divided into training, validation, and testing subsets.

# 11. Baseline Model — Decision Tree

A Decision Tree was used as the baseline model.

# 12. Bagging — Random Forest

Random Forest was used as the bagging ensemble.
n_estimators = 200
max_depth = 10
class_weight = balanced
random_state = 42

# 13. Boosting — XGBoost

XGBoost was used as the boosting ensemble.

n_estimators = 100
max_depth = 2
learning_rate = 0.05
subsample = 0.8

# 14. Heterogeneous Stacking

A heterogeneous stacking classifier was implemented using different base learners.

# 15. Model Evaluation

All models were evaluated on the same untouched test set.

The following metrics were used:

- ROC-AUC
- F1-score
- Precision
- Recall
- Confusion matrix

### ROC-AUC

ROC-AUC measures the ability of the model to distinguish between the two classes across classification thresholds.

### Precision

Precision measures the proportion of predicted positive cases that are actually positive.

### Recall

Recall measures the proportion of actual positive cases that are correctly identified.

### F1-score

F1-score is the harmonic mean of precision and recall.

### Confusion Matrix

The confusion matrix provides:

- True Positives
- True Negatives
- False Positives
- False Negatives

# 16. Explainability

SHAP (SHapley Additive exPlanations) was used to explain the selected best-performing model.

# 17. Global SHAP Explainability
The SHAP summary plot shows:

- Feature importance
- Direction of contribution
- Distribution of feature effects

The SHAP bar plot provides a ranking based on mean absolute SHAP contribution.


# 18. Final Conclusion
A Decision Tree was established as the baseline and compared with Random Forest, XGBoost, and a heterogeneous stacking ensemble.

All models were evaluated on the same untouched test set using ROC-AUC, F1-score, precision, recall, and confusion matrices.

Cross-validation was used during model selection, while the stacking architecture used out-of-fold predictions to reduce meta-learning leakage.

SHAP was used to provide both global and individual-level explanations of the selected model. This allows the model's predictive behaviour to be examined rather than treating the model as a completely opaque system.
