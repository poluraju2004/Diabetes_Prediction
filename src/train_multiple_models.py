import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC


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
    "logistic_regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "decision_tree": DecisionTreeClassifier(
        random_state=42
    ),

    "random_forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "knn": KNeighborsClassifier(
        n_neighbors=5
    ),

    "svm": LinearSVC(
        random_state=42,
        max_iter=5000
    )
}

for name, model in models.items():

    print(f"\nTraining {name}...")

    if name in ["logistic_regression", "knn", "svm"]:
        model.fit(X_train_scaled, y_train)
    else:
        model.fit(X_train, y_train)

    joblib.dump(
        model,
        f"../models/{name}.pkl"
    )

    print(f"{name}.pkl saved successfully.")

joblib.dump(
    scaler,
    "../models/scaler.pkl"
)

print("\nAll models trained and saved successfully.")