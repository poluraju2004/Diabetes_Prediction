import pandas as pd
import numpy as np

df = pd.read_csv("../Dataset/cleaned_diabetes.csv")

print("Cleaned Dataset:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nDiabetes Count:")
print(df["diabetes"].value_counts())

print("\nDiabetes Percentage:")
print(df["diabetes"].value_counts(normalize=True) * 100)

age = df["age"].to_numpy()
bmi = df["bmi"].to_numpy()
hba1c = df["HbA1c_level"].to_numpy()
blood_glucose = df["blood_glucose_level"].to_numpy()

print("\nAge Statistics:")
print("Mean:", np.mean(age))
print("Median:", np.median(age))
print("Standard Deviation:", np.std(age))
print("Minimum:", np.min(age))
print("Maximum:", np.max(age))

print("\nBMI Statistics:")
print("Mean:", np.mean(bmi))
print("Median:", np.median(bmi))
print("Standard Deviation:", np.std(bmi))
print("Minimum:", np.min(bmi))
print("Maximum:", np.max(bmi))

print("\nHbA1c Level Statistics:")
print("Mean:", np.mean(hba1c))
print("Median:", np.median(hba1c))
print("Standard Deviation:", np.std(hba1c))
print("Minimum:", np.min(hba1c))
print("Maximum:", np.max(hba1c))

print("\nBlood Glucose Level Statistics:")
print("Mean:", np.mean(blood_glucose))
print("Median:", np.median(blood_glucose))
print("Standard Deviation:", np.std(blood_glucose))
print("Minimum:", np.min(blood_glucose))
print("Maximum:", np.max(blood_glucose))

print("\nAverage Values by Diabetes:")

print(df.groupby("diabetes")[["age", "bmi", "HbA1c_level", "blood_glucose_level"]].mean())

print("\nCorrelation with Diabetes:")

correlation = df.corr(numeric_only=True)["diabetes"].sort_values(ascending=False)

print(correlation)