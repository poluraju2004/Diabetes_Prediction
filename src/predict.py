import pandas as pd
import joblib

model = joblib.load("../models/best_model.pkl")
scaler = joblib.load("../models/scaler.pkl")

df = pd.read_csv("../Dataset/cleaned_diabetes.csv")

df = pd.get_dummies(
    df,
    columns=["gender", "smoking_history"],
    drop_first=True,
    dtype=int
)

feature_columns = df.drop("diabetes", axis=1).columns.tolist()

results = pd.read_csv("../Results/model_comparison.csv")

best_model_name = results.loc[
    results["F1 Score"].idxmax(),
    "Model"
]

print("Best Model:", best_model_name)

print("\nEnter Patient Details")

gender = input("Gender (Male/Female/Other): ").strip()

age = float(input("Age: "))

hypertension = int(
    input("Hypertension (0 = No, 1 = Yes): ")
)

heart_disease = int(
    input("Heart Disease (0 = No, 1 = Yes): ")
)

smoking_history = input(
    "Smoking History (never/former/current/No Info/not current): "
).strip()

bmi = float(input("BMI: "))

hba1c_level = float(
    input("HbA1c Level: ")
)

blood_glucose_level = float(
    input("Blood Glucose Level: ")
)

patient = pd.DataFrame({
    "gender": [gender],
    "age": [age],
    "hypertension": [hypertension],
    "heart_disease": [heart_disease],
    "smoking_history": [smoking_history],
    "bmi": [bmi],
    "HbA1c_level": [hba1c_level],
    "blood_glucose_level": [blood_glucose_level]
})

patient = pd.get_dummies(
    patient,
    columns=["gender", "smoking_history"],
    drop_first=True,
    dtype=int
)

patient = patient.reindex(
    columns=feature_columns,
    fill_value=0
)

if best_model_name in [
    "Logistic Regression",
    "KNN",
    "SVM"
]:
    patient_input = scaler.transform(patient)
else:
    patient_input = patient

prediction = model.predict(patient_input)[0]

print("\nPrediction Result")
print("-----------------")

if prediction == 1:
    print("Result: Diabetes")
else:
    print("Result: No Diabetes")