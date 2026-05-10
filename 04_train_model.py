
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# load and prepare data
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

# ====================================
# Build the neural network
# ====================================

class ChurnModel(nn.Module):
    def __init__(self, input_size):
        super(ChurnModel, self).__init__()
        self.layer1 = nn.Linear(input_size, 64)
        self.layer2 = nn.Linear(64, 32)
        self.layer3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.sigmoid(self.layer3(x))
        return x

# Create the model
input_size = X_train.shape[1]
model = ChurnModel(input_size)
print("Model created !")

# ===================================
# Convert data to PyTorch tensors
# ===================================

X_train_tensor = torch.FloatTensor(X_train.copy())
X_test_tensor = torch.FloatTensor(X_test.copy())
y_train_tensor = torch.FloatTensor(y_train.values.copy()).unsqueeze(1)
y_test_tensor = torch.FloatTensor(y_test.values.copy()).unsqueeze(1)

print("Tensors created!")


# ====================================
# Set up training tools
# ====================================

# Loss function - measures how wrong the AI is
critertion = nn.BCELoss()

# optimizer - fixes the AI's mistakes
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print("Training tools ready !")


# ========================================
#Training loop - this is where the AI actually learns !
# ========================================

# numbers of times we go through all the training data
epochs = 100

# list to store loss values so we can plot them later
train_losses = []

print("\n" + "=" * 50)
print("TRAINING STARTED")
print("=" * 50)

for epoch in range(epochs):

    #step 1 - forward pass: AI makes prediction
    prediction = model(X_train_tensor)

    # step 2 - calculate loss: how wrong was the AI?
    loss = critertion(prediction, y_train_tensor)

    #step 3 - zero the gradient (reset before each step)
    optimizer.zero_grad()

    # step 4 - backward pass: calculate how to improve
    loss.backward()

    # step 5 - update the model weights
    optimizer.step()

    # save the loss for this epoch
    train_losses.append(loss.item())

    # print progress every 10 epochs
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.4f}")

print("\nTraining complete!")

# ===================================
# plot the training loss
# ==================================
plt.figure(figsize=(10, 5))
plt.plot(train_losses, color='blue', label='Training Loss')
plt.title('AI Learning Progress')
plt.xlabel('Epoch (number of items AI has seen the data')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('training_loss.png')
plt.show()
print("Training chart saved !")


