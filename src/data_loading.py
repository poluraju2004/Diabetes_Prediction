import pandas as pd

print("Load dataset")
df = pd.read_csv("C:/Users/polur/Desktop/Diabetes prediction/Dataset/diabetes_prediction_dataset.csv")

print(df)
print("\n")

print("first 5 row: ")
print(df.head())

print("Last 5 rows:")
print(df.tail())

print("Data set shape:")
print(df.shape)

print("dataset Inforamation:")
print(df.info())

print("Column names:")
print(df.columns)

print("dataset Datatype")
print(df.dtypes)

print("display index range")
print(df.index)

print("Summary statistics")
print(df.describe())

print("\nMissing Values After Replacing Zero:")
print(df.isnull().sum())

print("Save cleaned dataset")
df.to_csv("../Dataset/cleaned_diabetes.csv", index=False)

print("\nCleaned dataset saved successfully!")

print("\nFinal Dataset Shape:")
print(df.shape)