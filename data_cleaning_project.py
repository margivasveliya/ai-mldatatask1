import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder

df = pd.read_csv("iris_dataset.csv")

print("\n--- Basic Dataset Info ---")
print(df.info())

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Missing Values in Each Column ---")
print(df.isnull().sum())

num_cols = df.select_dtypes(include=['float64', 'int64']).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

cat_cols = df.select_dtypes(include=['object']).columns
df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])

if 'species' in df.columns:
    le = LabelEncoder()
    df['species_encoded'] = le.fit_transform(df['species'])

scaler = StandardScaler()
scaled_data = scaler.fit_transform(df[num_cols])
scaled_df = pd.DataFrame(scaled_data, columns=[col + "_scaled" for col in num_cols])
df = pd.concat([df, scaled_df], axis=1)

for col in num_cols:
    print(f"\nBoxplot for: {col}")
    sns.boxplot(x=df[col])
    plt.title(f"Outlier Detection: {col}")
    plt.show()

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]

print("\n--- Cleaned Dataset Preview ---")
print(df.head())

df.to_csv("iris_dataset_cleaned.csv", index=False)
print("\n✅ Cleaned data saved as: iris_dataset_cleaned.csv")

