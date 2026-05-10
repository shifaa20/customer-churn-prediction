import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#load datasets
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
print("Data loaded successfully!")

# fix TotalCharges column - convert from text to number
print("\n" + "=" * 50)
print("FIXING TOTALCHARGES COLUMNS")
print("=" * 50)

#show the problem first
print(f"TotalCharges type BEFORE fix: {df['TotalCharges'].dtype}")

# convert TotalCharges from text to numbers
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce') # convert txt to num \ unknown cells like " " turns to NaN

# show after fix
print(f"TotalCharges type AFTER fix: {df['TotalCharges'].dtype}")

# find missing values after fixing TotalCharges
print("\n" + "=" * 50)
print("MISSING VALUES AFTER FIX")
print("=" * 50)
print(f"Missing values in TotalCharges: {df['TotalCharges'].isnull().sum()}") #counts how many NaN values exist

#remove rows with missing values
df = df.dropna()
print(f"Rows after removing missing values: {df.shape[0]}")

# remove customerID column - it is not useful for AI
print("\n" + "=" * 50)
print("REMOVING UNNECESSARY COLUMNS")
print("=" * 50)
print(f"Columns BEFORE: {df.shape[1]}")

df = df.drop('customerID', axis=1) #remove the ID from the column

print(f"Columns AFTER: {df.shape[1]}")

# convert text columns to numbers
print("\n" + "=" * 50)
print("CONVERTING TEXT COLUMNS TO NUMBERS")
print("=" * 50)

# convert target column churn - Yes becomes 1, No becomes 0
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# convert all other text columns to numbers
df = pd.get_dummies(df, drop_first=True)

print(f"Columns after converting: {df.shape[1]}")
print(f"\nColumn names:\n{df.columns.tolist()}")

# split data into features X & target Y
print("\n" + "=" * 50)
print("SPLITTING FEATURES AND TARGET")
print("=" * 50)

y = df['Churn']
X = df.drop('Churn', axis=1)

print(f"Features (X) shape: {X.shape}")
print(f"Target (y) shape: {y.shape}")

# split data into training & testing sets
print("\n" + "=" * 50)
print("SPLITTING TRAIN AND TEST SETS")
print("=" * 50)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {X_train.shape[0]} customers")
print(f"Testing set size: {X_test.shape[0]} customers")

# scale the numbers
print("\n" + "=" * 50)
print("SCALING THE NUMBERS")
print("=" * 50)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler() #creates a scaling tool and stores it in scaler
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Scaling done!")
print(f"First row of X_train after scaling:\n{X_train[0]}")