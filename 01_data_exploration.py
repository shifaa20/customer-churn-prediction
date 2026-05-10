import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#load the data sets
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

#check the shape of the datasets
print("=" * 50)
print("DATASET SHAPE")
print("=" * 50)
print(f"Rows (customers): {df.shape[0]}")
print(f"Columns (features): {df.shape[1]}")

#show the first 5 rows
print("\n" + "=" * 50)
print("FIRST 5 ROWS")
print("=" * 50)
print(df.head())

# show columns names and data types
print("\n" + "=" * 50)
print("COLUMN NAMES & DATA TYPES")
print("=" * 50)
print(df.dtypes) #shows every column name and type of data

# check for missing values
print("\n" + "=" * 50)
print("MISSING VALUES PER COLUMN")
print("=" * 50)
missing = df.isnull().sum()
print(missing[missing > 0])
print(f"\nTotal missing values: {df.isnull().sum().sum()}")

# check the target column - what we're predicting
print("\n" + "=" * 50)
print("CHURN DISTRIBUTION")
print("=" * 50)
print(df['Churn'].value_counts()) #picks the churn from DS/ count how many yes & no
print(f"\nChurn rate: {df['Churn'].value_counts(normalize=True)['Yes']*100:.2f}%") #calculate the percentage & print it