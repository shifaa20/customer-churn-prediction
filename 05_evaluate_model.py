import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from pandas.core.interchange.from_dataframe import primitive_column_to_ndarray
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# =============================
# load & prepare data
# ============================

df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna()
df = df.drop('customerID', axis=1)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
df = pd.get_dummies(df, drop_first=True)

y = df['Churn']
X = df.drop('Churn', axis=1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Data ready!")

# =========================
# build and retrain the model
# =========================
class ChurnModel(nn.Module):
    def __init__(self, input_size):
        super(ChurnModel, self).__init__()
        self.layer1 = nn.Linear(input_size, 64)
        self.layer2 = nn.Linear(64, 32)
        self.layer3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self,x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.sigmoid(self.layer3(x))
        return x


# =========================
# convert to tensors
# ========================

X_train_tensor = torch.FloatTensor(X_train.copy())
X_test_tensor = torch.FloatTensor(X_test.copy())
y_train_tensor = torch.FloatTensor(y_train.values.copy()).unsqueeze(1)
y_test_tensor = torch.FloatTensor(y_test.values.copy()).unsqueeze(1)

# =======================
# create model
# ======================
input_size = X_train.shape[1]
model = ChurnModel(input_size)

#========================
# train the model
# ======================
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 100
for epoch in range(epochs):
    predictions = model(X_train_tensor)
    loss = criterion(predictions, y_train_tensor)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("Model trained!")

#===============================
# make prediction on test data
#==============================
print("\n" + "=" * 50)
print("MAKING PREDICTIONS")
print("=" * 50)

# tell pytorch we r not training anymore - just prediction
with torch.no_grad():
    test_prediction = model(X_test_tensor)

# convert prediction from probabilities to 0 or 1
# if prediction > 0.5 -> customer will churn (1)
# if prediction < 0.5 -> customer will stay (0)
predicted_classes = (test_prediction >= 0.5).float()

# convert tensor back to numby for evaluation
y_pred = predicted_classes.numpy().flatten()
y_true = y_test.values

print(f"Total customers predicted: {len(y_pred)}")
print(f"Predicted to churn: {int(y_pred.sum())}")
print(f"Predicted to stay: {int(len(y_pred) - y_pred.sum())}")


# ===========================
# measures how accurate our AI is
# ===========================
print("\n" + "=" * 50)
print("MODEL ACCURACY RESULTS")
print("=" * 50)

# overall accuracy
accuracy = accuracy_score(y_true, y_pred)
print(f"Overall Accuracy: {accuracy*100:.2f}%")

# detailed report
print("\n" + "=" * 50)
print("DETAILED CLASSIFICATION REPORT")
print("=" * 50)
print(classification_report(y_true, y_pred, target_names=['Stay', 'Churn']))


# =================================
# confusion matrix - visual presentation of prediction
# ================================
print("\n" + "=" * 50)
print("CONFUSION MATRIX")
print("=" * 50)

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted Stay', 'Predicted Churn'],
            yticklabels=['Actually Stayed', 'Actually Churned'])
plt.title('Confusion Matrix - How Well Did Our AI Do?')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()

print(f"\nTrue Negatives  (Predicted Stay,  Actually Stayed):  {cm[0][0]}")
print(f"False Positives (Predicted Churn, Actually Stayed):  {cm[0][1]}")
print(f"False Negatives (Predicted Stay,  Actually Churned): {cm[1][0]}")
print(f"True Positives  (Predicted Churn, Actually Churned): {cm[1][1]}")

# ========================
# final summary
# =======================
print("\n" + "=" * 50)
print("FINAL PROJECT SUMMARY")
print("=" * 50)
print(f"Total test customers: {len(y_true)}")
print(f"Correctly predicted: {int((y_pred == y_true).sum())}")
print(f"Incorrectly predicted: {int((y_pred != y_true).sum())}")
print(f"Final Accuracy: {accuracy*100:.2f}%")
print("\nProject Complete! Your AI can predict customer churn!")