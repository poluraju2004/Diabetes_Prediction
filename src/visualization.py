import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("../Dataset/cleaned_diabetes.csv")

charts_path = r"C:\Users\polur\Desktop\Diabetes prediction\Charts"

sns.set_theme(style="whitegrid")

plt.figure(figsize=(6, 4))
sns.countplot(x="diabetes", data=df)
plt.title("Diabetes Distribution")
plt.xlabel("Diabetes")
plt.ylabel("Number of Patients")
plt.tight_layout()
plt.savefig(f"{charts_path}\\diabetes_distribution.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

plt.figure(figsize=(6, 4))
sns.countplot(x="gender", data=df)
plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Patients")
plt.tight_layout()
plt.savefig(f"{charts_path}\\gender_distribution.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="age", bins=30, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(f"{charts_path}\\age_distribution.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="bmi", bins=30, kde=True)
plt.title("BMI Distribution")
plt.xlabel("BMI")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(f"{charts_path}\\bmi_distribution.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="HbA1c_level", bins=20, kde=True)
plt.title("HbA1c Level Distribution")
plt.xlabel("HbA1c Level")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(f"{charts_path}\\hba1c_distribution.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="blood_glucose_level", bins=30, kde=True)
plt.title("Blood Glucose Level Distribution")
plt.xlabel("Blood Glucose Level")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(f"{charts_path}\\blood_glucose_distribution.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

plt.figure(figsize=(7, 5))
sns.countplot(x="hypertension", hue="diabetes", data=df)
plt.title("Hypertension vs Diabetes")
plt.xlabel("Hypertension")
plt.ylabel("Number of Patients")
plt.tight_layout()
plt.savefig(f"{charts_path}\\hypertension_vs_diabetes.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

plt.figure(figsize=(7, 5))
sns.countplot(x="heart_disease", hue="diabetes", data=df)
plt.title("Heart Disease vs Diabetes")
plt.xlabel("Heart Disease")
plt.ylabel("Number of Patients")
plt.tight_layout()
plt.savefig(f"{charts_path}\\heart_disease_vs_diabetes.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

plt.figure(figsize=(9, 5))
sns.countplot(x="smoking_history", hue="diabetes", data=df)
plt.title("Smoking History vs Diabetes")
plt.xlabel("Smoking History")
plt.ylabel("Number of Patients")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f"{charts_path}\\smoking_history_vs_diabetes.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

plt.figure(figsize=(8, 5))
sns.boxplot(x="diabetes", y="age", data=df)
plt.title("Age vs Diabetes")
plt.xlabel("Diabetes")
plt.ylabel("Age")
plt.tight_layout()
plt.savefig(f"{charts_path}\\age_vs_diabetes.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

plt.figure(figsize=(8, 5))
sns.boxplot(x="diabetes", y="bmi", data=df)
plt.title("BMI vs Diabetes")
plt.xlabel("Diabetes")
plt.ylabel("BMI")
plt.tight_layout()
plt.savefig(f"{charts_path}\\bmi_vs_diabetes.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

plt.figure(figsize=(8, 5))
sns.boxplot(x="diabetes", y="HbA1c_level", data=df)
plt.title("HbA1c Level vs Diabetes")
plt.xlabel("Diabetes")
plt.ylabel("HbA1c Level")
plt.tight_layout()
plt.savefig(f"{charts_path}\\hba1c_vs_diabetes.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

plt.figure(figsize=(8, 5))
sns.boxplot(x="diabetes", y="blood_glucose_level", data=df)
plt.title("Blood Glucose Level vs Diabetes")
plt.xlabel("Diabetes")
plt.ylabel("Blood Glucose Level")
plt.tight_layout()
plt.savefig(f"{charts_path}\\blood_glucose_vs_diabetes.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

numeric_columns = [
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
    "diabetes"]

plt.figure(figsize=(10, 7))
sns.heatmap(
    df[numeric_columns].corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{charts_path}\\correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("All charts saved successfully.")