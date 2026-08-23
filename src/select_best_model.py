import pandas as pd
import joblib
import os

results = pd.read_csv("../Results/model_comparison.csv")

print("\nModel Comparison:")
print(results.to_string(index=False))

best_model_name = results.loc[
    results["F1 Score"].idxmax(),
    "Model"
]

best_f1_score = results.loc[
    results["F1 Score"].idxmax(),
    "F1 Score"
]

print("\nBest Model:", best_model_name)
print("Best F1 Score:", best_f1_score)

model_files = {
    "Logistic Regression": "../models/logistic_regression.pkl",
    "Decision Tree": "../models/decision_tree.pkl",
    "Random Forest": "../models/random_forest.pkl",
    "KNN": "../models/knn.pkl",
    "SVM": "../models/svm.pkl"
}

best_model_path = model_files[best_model_name]

if not os.path.exists(best_model_path):
    print("\nError: Selected model file not found.")
    print("Expected file:", best_model_path)
    exit()

best_model = joblib.load(best_model_path)

joblib.dump(
    best_model,
    "../models/best_model.pkl"
)

print("\nBest model saved successfully.")
print("File: ../models/best_model.pkl")