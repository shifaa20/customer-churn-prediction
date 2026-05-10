import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from pyexpat import features
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sympy.stats.rv import probability

# ============================================================
# Load and prepare data
# ============================================================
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


# ============================================================
# Build and train the model
# ============================================================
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

# Convert to tensors
X_train_tensor = torch.FloatTensor(X_train.copy())
y_train_tensor = torch.FloatTensor(y_train.values.copy()).unsqueeze(1)

# Create and train model
input_size = X_train.shape[1]
model = ChurnModel(input_size)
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


# ============================================================
# Save the trained model to a file
# ============================================================
print("\n" + "=" * 50)
print("SAVING THE MODEL")
print("=" * 50)

# Save the model
torch.save(model.state_dict(), 'churn_model.pth') #gets all the learned weights and patterns from the AI / # '  the file name where we save it'
print("Model saved as churn_model.pth!")


# =====================================
# load the saved model
# ====================================
print("\n" + "=" * 50)
print("LOADING THE MODEL")
print("=" * 50)

# create a fresh model and load the saved weights
loaded_model = ChurnModel(input_size) # create a brand new model
loaded_model.load_state_dict(torch.load('churn_model.pth')) # opens the saved file & puts saved weight back into the model
loaded_model.eval() # Tells PyTorch we are done training and just want to predict
print("Model loaded successfully")


# =============================
# create a prediction function
# ============================
def predict_churn(customer_data):
    """
    takes a customer's data and predicts if they will churn
    customer_data = a list of customer features
    """

    # convert customer data to tensor
    customer_tensor = torch.FloatTensor(customer_data).unsqueeze(0)

    # Make prediction
    with torch.no_grad():
        prediction = loaded_model(customer_tensor)

    # Get probability
    probability = prediction.item()

    # Make decision
    if probability >= 0.5:
        result = "WILL CHURN"
        action = "⚠️  This customer is likely to leave! Take action now!"
    else:
        result = "WILL STAY"
        action = "✅  This customer is likely to stay."

    return probability, result, action

# =============================
# test with a brand new customer
# create fake customer to test AI
# ===============================
print("\n" + "=" * 50)
print("PREDICTION FOR A NEW CUSTOMER")
print("=" * 50)

# get the column names our model expects
features_columns = X.columns.tolist()
print(f"Model expects {len(features_columns)} features")

# create a new customer
# we start with a template of all zeros
new_customer = pd.DataFrame([{col: 0 for col in features_columns}])

# fill in the customer details
# customer profile:
# new costumer (tenure = 2 months )
# month to month contract (highest churn risk )
# high monthly charges ($85)
# no online security
# pays by electronic

new_customer['tenure'] = 2
new_customer['MonthlyCharges'] = 85.0
new_customer['TotalCharges'] = 170.0
new_customer['SeniorCitizen'] = 0
new_customer['Contract_One year'] = 0
new_customer['Contract_Two year'] = 0
new_customer['PaymentMethod_Electronic check'] = 1
new_customer['PaperlessBilling_Yes'] = 1
new_customer['OnlineSecurity_Yes'] = 0
new_customer['TechSupport_Yes'] = 0

# scale the customer data using the same scaler
new_customer_scaled = scaler.transform(new_customer)

# make prediction
probability, result, action = predict_churn(new_customer_scaled[0])

print(f"\nCustomer Profile:")
print(f"  Tenure: 2 months (new customer)")
print(f"  Monthly Charges: $85")
print(f"  Contract: Month to Month")
print(f"  Payment: Electronic Check")
print(f"\nPrediction: {result}")
print(f"Probability of Churning: {probability*100:.2f}%")
print(action)

# ===============================
# test with a loyal customer
# ==============================
print("\n" + "=" * 50)
print("PREDICTING FOR A LOYAL CUSTOMER")
print("=" * 50)

# create a loyal customer profile
loyal_customer = pd.DataFrame([{col: 0 for col in features_columns}])

# loyal customer profile :
# long term customer (tenure = 60 months )
# two year contract ( lowest churn risk)
# low monthly charges ($45)
# has online security
# pays by credit card

loyal_customer['tenure'] = 60
loyal_customer['MonthlyCharges'] = 45.0
loyal_customer['TotalCharges'] = 2700.0
loyal_customer['SeniorCitizen'] = 0
loyal_customer['Contract_One year'] = 0
loyal_customer['Contract_Two year'] = 1
loyal_customer['PaymentMethod_Electronic check'] = 0
loyal_customer['PaperlessBilling_Yes'] = 0
loyal_customer['OnlineSecurity_Yes'] = 1
loyal_customer['TechSupport_Yes'] = 1

# scale the customer data
loyal_customer_scaled = scaler.transform(loyal_customer)

# make prediction
probability, result, action = predict_churn(loyal_customer_scaled[0])

print(f"\nCustomer Profile:")
print(f"  Tenure: 60 months (loyal customer)")
print(f"  Monthly Charges: $45")
print(f"  Contract: Two Year")
print(f"  Payment: Credit Card")
print(f"\nPrediction: {result}")
print(f"Probability of Churning: {probability*100:.2f}%")
print(action)

print("\n" + "=" * 50)
print("PROJECT COMPLETE!")
print("=" * 50)
