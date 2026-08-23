import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


df = pd.read_csv("../Dataset/cleaned_diabetes.csv")

df = pd.get_dummies(
    df,
    columns=["gender", "smoking_history"],
    drop_first=True,
    dtype=int
)

X = df.drop("diabetes", axis=1)
y = df["diabetes"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


models = {
    "Logistic Regression": ("../models/logistic_regression.pkl", True),
    "Decision Tree": ("../models/decision_tree.pkl", False),
    "Random Forest": ("../models/random_forest.pkl", False),
    "KNN": ("../models/knn.pkl", True),
    "SVM": ("../models/svm.pkl", True)
}


results = []


for name, (model_path, use_scaled_data) in models.items():

    print(f"\nEvaluating {name}...")

    model = joblib.load(model_path)

    if use_scaled_data:
        y_pred = model.predict(X_test_scaled)
    else:
        y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("Accuracy :", accuracy)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1 Score :", f1)


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)


print("\n")
print("=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(
    results_df.to_string(index=False)
)


results_folder = r"C:\Users\polur\Desktop\Diabetes prediction\Results"

os.makedirs(
    results_folder,
    exist_ok=True
)


results_file = os.path.join(
    results_folder,
    "model_comparison.csv"
)


results_df.to_csv(
    results_file,
    index=False
)


print("\nModel comparison saved successfully.")

print("\nSaved Location:")
print(results_file)