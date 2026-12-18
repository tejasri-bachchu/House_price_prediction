import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# =============================
# Title
# =============================
st.title("🏠 House Rent Prediction App")
st.write("Predict house rent using Machine Learning (Linear Regression)")

# =============================
# Load Dataset
# =============================
@st.cache_data
def load_data():
    data = pd.read_csv("Hyderabad_House_Data.csv")
    return data

data = load_data()

st.subheader("Dataset Preview")
st.dataframe(data.head())

# =============================
# Data Preprocessing
# =============================

# Washrooms
data['Washrooms'] = pd.to_numeric(data['Washrooms'], errors='coerce')
data['Washrooms'] = data['Washrooms'].fillna(data['Washrooms'].median())

# Tennants
data['Tennants'] = pd.to_numeric(data['Tennants'], errors='coerce')
data['Tennants'] = data['Tennants'].fillna(data['Tennants'].median())

# Area
data['Area'] = data['Area'].astype(str).str.extract('(\d+)')
data['Area'] = pd.to_numeric(data['Area'], errors='coerce')
data['Area'] = data['Area'].fillna(data['Area'].median())

# Price
data['Price'] = (
    data['Price']
    .astype(str)
    .str.replace(r'[^\d.]', '', regex=True)
)
data['Price'] = data['Price'].astype(float)

# =============================
# Feature & Target
# =============================
X = data.drop('Price', axis=1)
y = data['Price']

# One Hot Encoding
X = pd.get_dummies(X, drop_first=True)

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Model Training
model = LinearRegression()
model.fit(X_train, y_train)

# =============================
# User Input Section
# =============================
st.subheader("Enter House Details")

area = st.number_input("Area (sqft)", min_value=200, max_value=10000, value=1400)
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=2)
washrooms = st.number_input("Washrooms", min_value=1, max_value=10, value=2)

# Create input dataframe
input_data = pd.DataFrame({
    'Area': [area],
    'Bedrooms': [bedrooms],
    'Washrooms': [washrooms]
})

# Match columns
input_data = pd.get_dummies(input_data)
input_data = input_data.reindex(columns=X.columns, fill_value=0)

# Scale input
input_scaled = scaler.transform(input_data)

# =============================
# Prediction
# =============================
if st.button("Predict House Rent"):
    prediction = model.predict(input_scaled)
    st.success(f"🏷️ Predicted House Rent: ₹ {prediction[0]:,.2f}")

# =============================
# Footer
# =============================
st.write("---")
st.write("Developed using Streamlit & Machine Learning")
