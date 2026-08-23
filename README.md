# 🩺 Diabetes Prediction Using Machine Learning

A complete Machine Learning project that predicts whether a patient is likely to have diabetes based on health-related features. The project covers the complete workflow from data analysis and visualization to model training, evaluation, model comparison, feature importance, model saving, and prediction.

## 🎯 Objectives

- Load and analyze the diabetes dataset
- Perform data cleaning and exploratory data analysis
- Perform statistical analysis using Pandas and NumPy
- Create visualizations using Matplotlib and Seaborn
- Encode categorical features
- Split data into training and testing sets
- Train multiple Machine Learning models
- Evaluate and compare model performance
- Perform ROC-AUC analysis
- Analyze feature importance
- Select the best-performing model
- Save trained models using Joblib
- Predict diabetes for new patient data

## 📊 Dataset

The dataset contains the following features:

| Feature | Description |
|---|---|
| `gender` | Patient gender |
| `age` | Patient age |
| `hypertension` | Hypertension status |
| `heart_disease` | Heart disease status |
| `smoking_history` | Smoking history |
| `bmi` | Body Mass Index |
| `HbA1c_level` | HbA1c level |
| `blood_glucose_level` | Blood glucose level |
| `diabetes` | Target variable |

**Target:**
- `0` → No Diabetes
- `1` → Diabetes

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook
- VS Code
- Git
- GitHub

## 🤖 Machine Learning Models

The following classification models were trained:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)

## 🔄 Project Workflow

```text
Dataset
   ↓
Data Loading
   ↓
Data Analysis
   ↓
Data Visualization
   ↓
Data Preprocessing
   ↓
Categorical Encoding
   ↓
Train-Test Split
   ↓
Feature Scaling
   ↓
Machine Learning Models
   ↓
Model Evaluation
   ↓
Model Comparison
   ↓
ROC-AUC Analysis
   ↓
Feature Importance
   ↓
Best Model Selection
   ↓
Diabetes Prediction

📈 Model Evaluation

The models were evaluated using:

Accuracy
Precision
Recall
F1 Score
Confusion Matrix
ROC-AUC
🏆 Model Results
Model	Accuracy	Precision	Recall	F1 Score
Random Forest	96.93%	94.89%	68.93%	79.85%
Logistic Regression	95.96%	86.92%	63.86%	73.62%
SVM	96.20%	96.80%	58.90%	73.24%
KNN	95.92%	88.57%	61.67%	72.71%
Decision Tree	94.74%	68.92%	73.47%	71.12%
🥇 Best Model

Random Forest was selected as the best-performing model based on the highest F1 Score.

Accuracy  : 96.93%
Precision : 94.89%
Recall    : 68.93%
F1 Score  : 79.85%
🔍 Feature Importance

Random Forest feature importance was calculated to identify the features that contribute most to the model predictions.

Output:

Notebook/Charts/feature_importance.csv
📈 ROC-AUC

ROC-AUC analysis was performed for all five models to measure their ability to distinguish between diabetes and non-diabetes classes.

Output:

Notebook/Charts/roc_auc_comparison.csv
💾 Saved Models

The trained models are saved using Joblib:

Notebook/
└── Model/
    ├── logistic_regression.pkl
    ├── decision_tree.pkl
    ├── random_forest.pkl
    ├── knn.pkl
    ├── svm.pkl
    ├── scaler.pkl
    └── best_model.pkl

best_model.pkl contains the selected best-performing model.

📁 Project Structure
Diabetes-Prediction/
│
├── Dataset/
│   └── cleaned_diabetes.csv
│
├── Notebook/
│   ├── DIABETES PREDICTION.ipynb
│   ├── Charts/
│   │   ├── model_comparison.csv
│   │   ├── feature_importance.csv
│   │   ├── roc_auc_comparison.csv
│   │   └── final_model_metrics.csv
│   └── Model/
│       ├── logistic_regression.pkl
│       ├── decision_tree.pkl
│       ├── random_forest.pkl
│       ├── knn.pkl
│       ├── svm.pkl
│       ├── scaler.pkl
│       └── best_model.pkl
│
├── src/
│   ├── data_loading.py
│   ├── data_cleaning.py
│   ├── visualization.py
│   ├── train_multiple_models.py
│   ├── model_comparison.py
│   ├── select_best_model.py
│   ├── predict.py
│   └── main.py
│
├── Charts/
├── Results/
├── models/
├── requirements.txt
├── README.md
└── .gitignore
⚙️ Installation

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL
cd Diabetes-Prediction

Create a virtual environment:

python -m venv venv

Activate it on Windows:

venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt
📦 Requirements
pandas
numpy
matplotlib
seaborn
scikit-learn
joblib
jupyter
📓 Run Jupyter Notebook

Start Jupyter:

jupyter notebook

Open:

Notebook/DIABETES PREDICTION.ipynb

Run the notebook cells in order.

To verify the virtual environment:

import sys
print(sys.executable)

It should point to:

...\Diabetes prediction\venv\Scripts\python.exe
🐍 Run Python Application

Activate the environment:

venv\Scripts\activate

Go to the source folder:

cd src

Run:

python main.py

The application provides:

1. Run Complete Project
2. Predict Diabetes
3. Exit

Select option 1 to run the complete project or option 2 to perform diabetes prediction.

📊 Output Files

The project generates:

model_comparison.csv
feature_importance.csv
roc_auc_comparison.csv
final_model_metrics.csv

These files contain model performance, feature importance, ROC-AUC results, and final evaluation metrics.

🚀 Future Improvements
Hyperparameter tuning
Cross-validation
SMOTE and class imbalance handling
Feature selection
Improve diabetes recall
Streamlit web application
Flask/FastAPI API
Interactive dashboard
Cloud deployment
Real-time prediction system
🎓 Skills Demonstrated

Python • Pandas • NumPy • Matplotlib • Seaborn • Data Cleaning • EDA • Feature Engineering • One-Hot Encoding • Feature Scaling • Machine Learning • Classification • Model Evaluation • ROC-AUC • Feature Importance • Joblib • Jupyter Notebook • Git • GitHub

⚠️ Disclaimer

This project is developed for educational and Machine Learning demonstration purposes only. The predictions generated by this project should not be considered a medical diagnosis or a replacement for professional medical advice.

👨‍💻 Author

Kataru Poluraju

B.Tech – Computer Science and Engineering (Data Science)

GitHub: https://github.com/poluraju2004
