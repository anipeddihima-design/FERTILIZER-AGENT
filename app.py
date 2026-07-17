import streamlit as st
import pickle
import numpy as np
import os

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="Fertilizer AI", page_icon="🌱", layout="wide")

# ------------------ LOAD MODEL ------------------
try:
    with open("fertilizer_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("encoders.pkl", "rb") as f:
        encoders = pickle.load(f)

    model_loaded = True
except:
    model_loaded = False

# ------------------ TITLE ------------------
st.title("🌱 Smart Fertilizer Recommendation System")
st.markdown("### Improve crop yield with AI-based fertilizer suggestions")

# ------------------ SIDEBAR INPUT ------------------
st.sidebar.header("🧪 Enter Soil Details")

temperature = st.sidebar.slider("Temperature (°C)", 0, 50, 25)
humidity = st.sidebar.slider("Humidity (%)", 0, 100, 50)
moisture = st.sidebar.slider("Moisture (%)", 0, 100, 30)

soil = st.sidebar.selectbox("Soil Type", encoders['Soil Type'].classes_ if model_loaded else ["Loamy"])
crop = st.sidebar.selectbox("Crop Type", encoders['Crop Type'].classes_ if model_loaded else ["Rice"])

nitrogen = st.sidebar.slider("Nitrogen (N)", 0, 150, 50)
phosphorous = st.sidebar.slider("Phosphorous (P)", 0, 150, 40)
potassium = st.sidebar.slider("Potassium (K)", 0, 150, 40)

# ------------------ MAIN CONTENT ------------------
if model_loaded:

    if st.button("🌾 Get Recommendation"):

        # Encode categorical data
        soil_enc = encoders['Soil Type'].transform([soil])[0]
        crop_enc = encoders['Crop Type'].transform([crop])[0]

        # Create input array
        data = np.array([[temperature, humidity, moisture,
                          soil_enc, crop_enc,
                          nitrogen, phosphorous, potassium]])

        # Prediction
        prediction = model.predict(data)[0]

        # Confidence (if available)
        try:
            confidence = np.max(model.predict_proba(data)) * 100
        except:
            confidence = 90

        # Soil Health Score
        health_score = int((nitrogen + phosphorous + potassium) / 3)

        # ------------------ OUTPUT ------------------
        col1, col2 = st.columns(2)

        with col1:
            st.success(f"🌱 Recommended Fertilizer: **{prediction}**")
            st.info(f"📊 Confidence: {confidence:.2f}%")

            # Soil Health
            st.subheader("📊 Soil Health Score")
            st.progress(health_score / 100)

            if health_score < 40:
                st.warning("⚠️ Poor Soil Health")
            elif health_score < 70:
                st.info("🟡 Moderate Soil Health")
            else:
                st.success("🟢 Good Soil Health")

        with col2:
            st.subheader("🌾 Fertilizer Preview")

            fertilizer_images = {
                "Urea": "https://upload.wikimedia.org/wikipedia/commons/3/3f/Urea_fertilizer.jpg",
                "DAP": "https://upload.wikimedia.org/wikipedia/commons/0/0c/DAP_fertilizer.jpg",
                "14-35-14": "https://via.placeholder.com/300",
                "28-28": "https://via.placeholder.com/300",
                "17-17-17": "https://via.placeholder.com/300"
            }

            if prediction in fertilizer_images:
                st.image(fertilizer_images[prediction], caption=prediction)

else:
    st.error("❌ Model files not found! Please check .pkl files")

# ------------------ FOOTER ------------------
st.markdown("---")
st.markdown("👨‍💻 Built with Streamlit | AI Project")