import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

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

# build the neural network
class ChurnModel(nn.Module): #create AI model & call it ChurnModel \ inherits all PyTorch neural network powers
    def __init__(self, input_size): # constructor - runs when we create the model \ input_size = how many features we are feeding in
        super(ChurnModel, self).__init__()
        self.layer1 = nn.Linear(input_size, 64) # input layer - 30 features coming in, 64 neurons
        self.layer2 = nn.Linear(64, 32) # hidden layer - takes 64 neurons compresses to 32
        self.layer3 = nn.Linear(32, 1) # output layer - gives final prediction 0 or 1
        self.relu = nn.ReLU() # activation function - helps learn complex patterns
        self.sigmoid = nn.Sigmoid() # converts output to number between 0 and 1

    def forward(self, x): # defines how data flows through the network
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.sigmoid(self.layer3(x))
        return x

# convert data to PyTorch tensors
X_train_tensor = torch.FloatTensor(X_train)
X_test_tensor = torch.FloatTensor(X_test)
y_train_tensor = torch.FloatTensor(y_train.values).unsqueeze(1)
y_test_tensor = torch.FloatTensor(y_test.values).unsqueeze(1)

# create the model
input_size = X_train.shape[1]
model = ChurnModel(input_size)

print(model)
print(f"\nInput size: {input_size}")