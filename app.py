import streamlit as st
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# =========================
# page configuration
# ========================
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="🔮",
    layout="centered"
)

# ==========================
# load & prepare data
# =========================
@st.cache_data
def load_and_prepare_data():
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
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns.tolist()

# =============================
# build the neural network
# ============================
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

# ================================
# train the model (behind the scene)
# ================================
@st.cache_resource
def train_model(X_train_scaled, y_train):
    X_train_tensor = torch.FloatTensor(X_train_scaled.copy())
    y_train_tensor = torch.FloatTensor(y_train.values.copy()).unsqueeze(1)
    model = ChurnModel(X_train_scaled.shape[1])
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(100):
        predictions = model(X_train_tensor)
        loss = criterion(predictions, y_train_tensor)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model

# ===========================
# load everything
# ==========================
X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_columns = load_and_prepare_data()
model = train_model(X_train_scaled, y_train)

# ===========================
# app title and description
# ===========================
st.title("🔮 Customer Churn Predictor")
st.markdown("### Predict if a customer is likely to leave the service")
st.markdown("---")

# ==========================
# sidebar - about the project
# ============================
st.sidebar.title("📊 About This Project")
st.sidebar.markdown("""
This AI model was built using:
- **PyTorch** Neural Network
- **Telco Customer Dataset** (7043 customers)
- **Accuracy: 78.25%**

**Developed for CS Thesis Project**
""")

st.sidebar.markdown("---")
st.sidebar.markdown("### How to Use:")
st.sidebar.markdown("""
1. Fill in the customer details
2. Click **Predict** button
3. See the prediction result
""")

# ======================
# customer input form
# ======================
st.markdown("## 📋 Enter Customer Details")

# Row 1
col1, col2 = st.columns(2)

with col1:
    tenure = st.slider(
        "Tenure (months)",
        min_value=0,
        max_value=72,
        value=12,
        help="How many months has the customer been with the company?"
    )

with col2:
    monthly_charges = st.slider(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=120.0,
        value=65.0,
        help="How much does the customer pay per month?"
    )

# Row 2
col3, col4 = st.columns(2)

with col3:
    contract = st.selectbox(
        "Contract Type",
        options=["Month-to-Month", "One Year", "Two Year"],
        help="What type of contract does the customer have?"
    )

with col4:
    payment_method = st.selectbox(
        "Payment Method",
        options=["Electronic Check", "Mailed Check", "Credit Card", "Bank Transfer"],
        help="How does the customer pay?"
    )

# Row 3
col5, col6 = st.columns(2)

with col5:
    online_security = st.selectbox(
        "Online Security",
        options=["Yes", "No"],
        help="Does the customer have online security?"
    )

with col6:
    tech_support = st.selectbox(
        "Tech Support",
        options=["Yes", "No"],
        help="Does the customer have tech support?"
    )

# Row 4
col7, col8 = st.columns(2)

with col7:
    senior_citizen = st.selectbox(
        "Senior Citizen",
        options=["No", "Yes"],
        help="Is the customer a senior citizen?"
    )

with col8:
    paperless_billing = st.selectbox(
        "Paperless Billing",
        options=["Yes", "No"],
        help="Does the customer use paperless billing?"
    )

# calculate totalcharges
total_charges = tenure * monthly_charges

st.markdown("---")

# ===========================
# prediction button
# ==========================
if st.button("🔮 Predict Churn", use_container_width=True):

    # Build customer data
    customer = pd.DataFrame([{col: 0 for col in feature_columns}])

    # Fill in the values
    customer['tenure'] = tenure
    customer['MonthlyCharges'] = monthly_charges
    customer['TotalCharges'] = total_charges
    customer['SeniorCitizen'] = 1 if senior_citizen == "Yes" else 0

    # Contract
    if contract == "One Year":
        customer['Contract_One year'] = 1
        customer['Contract_Two year'] = 0
    elif contract == "Two Year":
        customer['Contract_One year'] = 0
        customer['Contract_Two year'] = 1
    else:
        customer['Contract_One year'] = 0
        customer['Contract_Two year'] = 0

    # Payment Method
    if payment_method == "Electronic Check":
        customer['PaymentMethod_Electronic check'] = 1
    elif payment_method == "Mailed Check":
        customer['PaymentMethod_Mailed check'] = 1
    elif payment_method == "Credit Card":
        customer['PaymentMethod_Credit card (automatic)'] = 1

    # Online Security
    if online_security == "Yes":
        customer['OnlineSecurity_Yes'] = 1

    # Tech Support
    if tech_support == "Yes":
        customer['TechSupport_Yes'] = 1

    # Paperless Billing
    if paperless_billing == "Yes":
        customer['PaperlessBilling_Yes'] = 1

    # Scale and predict
    customer_scaled = scaler.transform(customer)
    customer_tensor = torch.FloatTensor(customer_scaled)

    with torch.no_grad():
        prediction = model(customer_tensor)

    probability = prediction.item()

    # ============================================================
    # Show Results
    # ============================================================
    st.markdown("---")
    st.markdown("## 🎯 Prediction Result")

    if probability >= 0.5:
        st.error(f"⚠️ This customer is likely to CHURN!")
        st.metric(
            label="Churn Probability",
            value=f"{probability*100:.2f}%",
            delta="High Risk"
        )
        st.markdown("""
        ### 💡 Recommended Actions:
        - Offer a **discount** on monthly charges
        - Suggest upgrading to a **longer contract**
        - Provide **free tech support** for 3 months
        - Assign a **dedicated account manager**
        """)
    else:
        st.success(f"✅ This customer is likely to STAY!")
        st.metric(
            label="Churn Probability",
            value=f"{probability*100:.2f}%",
            delta="Low Risk"
        )
        st.markdown("""
        ### 💡 Recommended Actions:
        - Send a **thank you** message
        - Offer a **loyalty reward**
        - Consider **upselling** additional services
        """)

    # Progress bar showing probability
    st.markdown("### Churn Risk Level:")
    st.progress(probability)

# ============================================================
# Footer
# ============================================================
st.markdown("---")
st.markdown("*Built with PyTorch & Streamlit | CS Thesis Project | by shifaa*")
