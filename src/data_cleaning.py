import pandas as pd
import numpy as np  


print("Load dataset")
df = pd.read_csv("C:/Users/polur/Desktop/Diabetes prediction/Dataset/diabetes_prediction_dataset.csv")
print(df)

print("print Dataset shape")
print(df.shape)

print("Missing Values")
print(df.isnull().sum())

print("Total Missing values")
print(df.isnull().sum().sum())

print("Check duplicate rows")
print(df.duplicated())

print("remove duplicates exists")
print(df.duplicated().sum())

print("if duplicates exists")
print(df.drop_duplicates(inplace=True))
print(df.drop_duplicates())

print("Shape After Removing Duplicates:")
print(df.shape)


print("Check invalid zero values")