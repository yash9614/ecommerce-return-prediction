import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Product Return Prediction",
    page_icon="📦",
    layout="centered"
)

st.title("📦 Product Return Prediction")
st.markdown("Enter the order details below to predict if the product is likely to be returned.")

# ---------------- Load Model ----------------
@st.cache_resource
def load_model():
    return joblib.load("artifacts/model_data.joblib")

model_data = load_model()
model = model_data["model"]
scaler = model_data["scaler"]
model_columns = model_data["model_columns"]
numeric_features = model_data["numeric_features"]
binary_flags = model_data["binary_flags"]
categorical_features = model_data["categorical_features"]
threshold = model_data["threshold"]

# ---------------- Input Form ----------------
st.subheader("Order Details")

col1, col2 = st.columns(2)

with col1:
    product_category = st.selectbox("Product Category", 
        ["Beauty", "Electronics", "Fashion", "Home", "Sports", "Toys", "Books"])
    
    sub_category = st.text_input("Sub Category (e.g. Laptops, Haircare)", "Laptops")
    
    brand = st.text_input("Brand (e.g. Brand_15)", "Brand_15")
    
    discount_percent = st.number_input("Discount %", min_value=0.0, max_value=100.0, value=30.0)
    
    product_rating = st.slider("Product Rating", 1.0, 5.0, 4.0, 0.1)
    
    review_count = st.number_input("Review Count", min_value=0, value=70)
    
    fragile_item = st.selectbox("Fragile Item", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    
    warranty_available = st.selectbox("Warranty Available", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")

with col2:
    product_return_rate = st.number_input("Product Return Rate", min_value=0.0, max_value=1.0, value=0.15, step=0.01)
    
    category_return_rate = st.number_input("Category Return Rate", min_value=0.0, max_value=1.0, value=0.12, step=0.01)
    
    brand_return_rate = st.number_input("Brand Return Rate", min_value=0.0, max_value=1.0, value=0.14, step=0.01)
    
    defect_rate = st.number_input("Defect Rate", min_value=0.0, max_value=1.0, value=0.05, step=0.01)
    
    seller_rating = st.slider("Seller Rating", 1.0, 5.0, 4.2, 0.1)
    
    seller_return_rate = st.number_input("Seller Return Rate", min_value=0.0, max_value=1.0, value=0.13, step=0.01)
    
    fulfillment_type = st.selectbox("Fulfillment Type", ["Marketplace Fulfilled", "Seller Fulfilled"])
    
    payment_method = st.selectbox("Payment Method", ["Credit Card", "Debit Card", "UPI", "COD", "Wallet"])

# More inputs
st.markdown("---")
col3, col4, col5 = st.columns(3)

with col3:
    quantity = st.number_input("Quantity", min_value=1, max_value=10, value=2)
    shipping_distance_km = st.number_input("Shipping Distance (km)", min_value=0.0, value=500.0)

with col4:
    delayed_delivery = st.selectbox("Delayed Delivery", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    wishlist_before_purchase = st.selectbox("Added to Wishlist", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")

with col5:
    product_page_views = st.number_input("Product Page Views", min_value=0, value=12)
    total_support_contacts = st.number_input("Total Support Contacts", min_value=0, value=1)
    log_price = st.number_input("Log Price (log1p of actual price)", min_value=0.0, value=6.5, step=0.1)

# ---------------- Predict Button ----------------
if st.button("Predict Return Probability", type="primary"):
    
    # Create input dataframe
    input_dict = {
        "discount_percent": discount_percent,
        "product_rating": product_rating,
        "review_count": review_count,
        "fragile_item": fragile_item,
        "warranty_available": warranty_available,
        "product_return_rate": product_return_rate,
        "category_return_rate": category_return_rate,
        "brand_return_rate": brand_return_rate,
        "defect_rate": defect_rate,
        "seller_rating": seller_rating,
        "seller_return_rate": seller_return_rate,
        "quantity": quantity,
        "shipping_distance_km": shipping_distance_km,
        "delayed_delivery": delayed_delivery,
        "wishlist_before_purchase": wishlist_before_purchase,
        "product_page_views": product_page_views,
        "total_support_contacts": total_support_contacts,
        "log_price": log_price,
        "product_category": product_category,
        "sub_category": sub_category,
        "brand": brand,
        "fulfillment_type": fulfillment_type,
        "payment_method": payment_method
    }
    
    input_df = pd.DataFrame([input_dict])
    
    # One-hot encode
    input_encoded = pd.get_dummies(input_df, columns=categorical_features, drop_first=True)
    
    # Align with training columns
    input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0)
    
    # Scale numeric features
    input_encoded[numeric_features] = scaler.transform(input_encoded[numeric_features])
    
    # Predict
    probability = model.predict_proba(input_encoded)[0][1]
    prediction = 1 if probability >= threshold else 0
    
    # Display result
    st.markdown("---")
    st.subheader("Prediction Result")
    
    if prediction == 1:
        st.error(f"**High Chance of Return**")
        st.write(f"Return Probability: **{probability:.1%}**")
        st.warning("Recommendation: Consider extra quality check or offer prepaid only.")
    else:
        st.success(f"**Low Chance of Return**")
        st.write(f"Return Probability: **{probability:.1%}**")
        st.info("This order looks safe to ship.")