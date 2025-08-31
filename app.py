import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os # Used to check if the model file exists
import base64

# Function to convert image to base64
def get_base64_image(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

# --- Load the Trained Model ---
# Ensure 'trained_model.sav' is in the same directory as this Streamlit app.
# This model is expected to be the full scikit-learn Pipeline (from train_model.py)
# which handles all preprocessing (apart from the manual categorical encoding done here)
# and then the prediction.
model_path = 'trained_model.sav'

# Check if the model file exists before trying to load it
if not os.path.exists(model_path):
    st.error(f"Error: Model file '{model_path}' not found.")
    st.warning("Please run 'train_model.py' first to create the model file.")
    st.stop() # Stop the app if the model isn't found

try:
    loaded_model = pickle.load(open(model_path, 'rb'))
    st.success("Model loaded successfully! Ready for predictions.")
except Exception as e:
    st.error(f"Error loading the model: {e}")
    st.warning("Please verify the model file's integrity and ensure it was saved correctly.")
    st.stop() # Stop the app if model loading fails

# --- Prediction Function ---
def predict_price(year_input, km_driven_input, fuel_input, seller_type_input, transmission_input, owner_input):
    # DANGER: Your trained model expects 'year', not 'car_age'.
    # Remove car_age calculation and use year_input directly.
    # The order of columns in this DataFrame MUST match the order and names
    # of the features used to train your model (as shown in the error message).

    # Create a Pandas DataFrame from user inputs.
    # The columns here must be: 'year', 'km_driven', 'fuel', 'seller_type', 'transmission', 'owner'
    input_data = pd.DataFrame([[
        year_input,       # Pass 'year_input' directly
        km_driven_input,
        fuel_input,
        seller_type_input,
        transmission_input,
        owner_input
    ]], columns=['year', 'km_driven', 'fuel', 'seller_type', 'transmission', 'owner']) # Column names must match

    # --- Apply the same manual encoding as done during training ---
    # This step is crucial because your trained model expects numerical inputs for these features
    input_data.replace({'owner': {'First Owner': 0, 'Second Owner': 1, 'Third Owner': 0, 'Fourth & Above Owner': 1, 'Test Drive Car': 0}}, inplace=True)
    input_data.replace({'transmission': {'Manual': 0, 'Automatic': 1}}, inplace=True)
    input_data.replace({'seller_type': {'Individual': 0, 'Dealer': 1, 'Trustmark Dealer': 2}}, inplace=True)
    input_data.replace({'fuel': {'Petrol': 0, 'Diesel': 1, 'CNG': 2, 'LPG': 3, 'Electric': 4}}, inplace=True)

    # Convert numerical features to appropriate types if they aren't already
    input_data['km_driven'] = pd.to_numeric(input_data['km_driven'])
    # input_data['car_age'] = pd.to_numeric(input_data['car_age']) # This line should be removed as car_age is not used
    input_data['year'] = pd.to_numeric(input_data['year']) # Ensure 'year' is numeric

    # The 'loaded_model' will now receive numerically encoded features
    predicted_price_log = loaded_model.predict(input_data)[0]

    # Inverse transform the log-transformed prediction back to the original price scale
    # Inside your predict_price function, before np.expm1()
    predicted_price_log = loaded_model.predict(input_data)[0]
    predicted_price = np.expm1(predicted_price_log)
    st.success(f"Predicted Price : {predicted_price_log}")

    return predicted_price

# --- Streamlit App Main Function ---
def main():
    st.set_page_config(page_title="Car Price Predictor", layout="centered")
    
    # Hide Streamlit header and add background image
    bg_image = get_base64_image("2322_1_57620_600x600.png")
    st.markdown(f"""
    <style>
    header[data-testid="stHeader"] {{ display: none; }}
    .stApp {{ 
        background-image: url("data:image/png;base64,{bg_image}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}
    .main .block-container {{
        background-color: rgba(255, 255, 255, 0.9);
        padding: 2rem;
        border-radius: 10px;
        margin-top: 2rem;
    }}
    </style>
    """, unsafe_allow_html=True)

    st.title("🚗 Car Selling Price Prediction Web App")
    st.markdown("Enter the car details below to get an estimated selling price.")

    st.header("Car Details")

    # Input fields for car features
    year = st.number_input('Manufacturing Year', min_value=1990, max_value=2024, value=2015, step=1)
    km_driven = st.number_input('Kilometers Driven', min_value=0, max_value=500000, value=50000, step=1000)
    fuel = st.selectbox('Fuel Type', ['Petrol', 'Diesel', 'CNG', 'LPG', 'Electric'])
    seller_type = st.selectbox('Seller Type', ['Individual', 'Dealer', 'Trustmark Dealer'])
    transmission = st.selectbox('Transmission Type', ['Manual', 'Automatic'])
    owner = st.selectbox('Number of Owners', ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car'])

    # Button to trigger prediction
    if st.button('Predict Selling Price'):
        try:
            # Call the prediction function with user inputs
            estimated_price = predict_price(year, km_driven, fuel, seller_type, transmission, owner)
        except Exception as e:
            st.error(f"Error during prediction: {e}")
            st.warning("Please double-check your input values and confirm model compatibility.")

    st.markdown("---")
    st.caption("Powered by Machine Learning")

# --- Run the Streamlit App ---
if __name__ == '__main__':
    main()
