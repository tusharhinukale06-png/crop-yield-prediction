import streamlit as st
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Crop Yield Predictor",
    page_icon="🌾",
    layout="wide"
)

# ── Load Model & Encoders ────────────────────────────────────
@st.cache_resource
def load_model():
    with open('models/model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    return model, encoders

model, encoders = load_model()

# ── Title ────────────────────────────────────────────────────
st.title("🌾 Crop Yield Prediction System")
st.markdown("Predict agricultural yield using Machine Learning trained on Indian crop data.")
st.divider()

# ── Input Section ────────────────────────────────────────────
st.subheader("📋 Enter Crop Details")

col1, col2 = st.columns(2)

with col1:
    state = st.selectbox(
        "🗺️ State",
        sorted(encoders['state'].classes_),
        help="Select the Indian state"
    )
    crop = st.selectbox(
        "🌱 Crop",
        sorted(encoders['crop'].classes_),
        help="Select the crop type"
    )
    year = st.slider(
        "📅 Year",
        min_value=2020,
        max_value=2030,
        value=2024,
        help="Select the prediction year"
    )

with col2:
    season = st.selectbox(
        "🌤️ Season",
        sorted(encoders['season'].classes_),
        help="Select the growing season"
    )
    area = st.number_input(
        "📐 Area (hectares)",
        min_value=100,
        max_value=10000000,
        value=100000,
        step=1000,
        help="Enter the farming area in hectares"
    )
    rainfall = st.number_input(
        "🌧️ Annual Rainfall (mm)",
        min_value=0,
        max_value=5000,
        value=1000,
        step=10,
        help="Enter expected annual rainfall"
    )

col3, col4 = st.columns(2)
with col3:
    fertilizer = st.number_input(
        "🧪 Fertilizer (kg/hectare)",
        min_value=0,
        max_value=5000,
        value=100,
        step=10,
        help="Enter fertilizer usage"
    )
with col4:
    pesticide = st.number_input(
        "🐛 Pesticide (kg/hectare)",
        min_value=0,
        max_value=1000,
        value=10,
        step=1,
        help="Enter pesticide usage"
    )

st.divider()

# ── Predict Button ────────────────────────────────────────────
if st.button("🔮 Predict Yield", type="primary", use_container_width=True):

    # Build input for model
    input_data = pd.DataFrame({
        'State_Encoded':    [encoders['state'].transform([state])[0]],
        'Season_Encoded':   [encoders['season'].transform([season])[0]],
        'Crop_Encoded':     [encoders['crop'].transform([crop])[0]],
        'Crop_Year':        [year],
        'Area':             [area],
        'Annual_Rainfall':  [rainfall],
        'Fertilizer':       [fertilizer],
        'Pesticide':        [pesticide]
    })

    # Make prediction
    prediction = model.predict(input_data)[0]
    total_production = prediction * area

    # Confidence range
    low = max(0, prediction - 0.74)
    high = prediction + 0.74

    # ── Results Display ───────────────────────────────────────
    st.subheader("📊 Prediction Results")

    col1, col2, col3 = st.columns(3)
    col1.metric("🌾 Predicted Yield", f"{prediction:.2f} t/ha")
    col2.metric("📐 Area", f"{area:,} ha")
    col3.metric("🏭 Total Production", f"{total_production:,.0f} tonnes")

    st.success(f"""
    ✅ **Prediction Complete!**

    For **{crop}** grown in **{state}** during **{season} season ({year})**:

    - 🌾 **Expected Yield:** {prediction:.2f} tonnes/hectare
    - 📦 **Total Expected Production:** {total_production:,.0f} tonnes
    - 📏 **Confidence Range:** {low:.2f} – {high:.2f} t/ha
    """)

    # ── Bar Chart ─────────────────────────────────────────────
    st.subheader("📈 Visual Summary")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Chart 1 - Yield estimate
    bars = axes[0].barh(
        ['Predicted Yield', 'Low Estimate', 'High Estimate'],
        [prediction, low, high],
        color=['#2ecc71', '#e74c3c', '#3498db'],
        edgecolor='white'
    )
    axes[0].set_xlabel('Yield (tonnes/hectare)')
    axes[0].set_title(f'{crop} Yield — {state}, {year}')
    for bar, val in zip(bars, [prediction, low, high]):
        axes[0].text(bar.get_width() + 0.05,
                     bar.get_y() + bar.get_height()/2,
                     f'{val:.2f} t/ha', va='center', fontweight='bold')
    axes[0].set_xlim(0, high + 2)

    # Chart 2 - Input summary
    input_labels = ['Rainfall\n(mm)', 'Fertilizer\n(kg/ha)', 'Pesticide\n(kg/ha)']
    input_values = [rainfall, fertilizer, pesticide]
    axes[1].bar(input_labels, input_values,
                color=['#3498db', '#f39c12', '#e74c3c'], edgecolor='white')
    axes[1].set_title('Your Input Parameters')
    axes[1].set_ylabel('Value')
    for i, val in enumerate(input_values):
        axes[1].text(i, val + max(input_values)*0.01,
                     str(val), ha='center', fontweight='bold')

    plt.tight_layout()
    st.pyplot(fig)

    # ── Info Box ──────────────────────────────────────────────
    st.info(f"""
    ℹ️ **Model Information:**
    - Algorithm: Random Forest Regressor (100 trees)
    - R² Accuracy: 86.7%
    - Mean Absolute Error: ±0.74 t/ha
    - Training Data: Indian crop data (multiple years)
    """)

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ About This App")
    st.markdown("""
    **Crop Yield Prediction System**

    ---

    **Algorithm:**
    Random Forest Regressor

    **Model Accuracy:**
    - R² Score: 86.7%
    - MAE: ±0.74 t/ha

    ---

    **Input Features:**
    - State
    - Crop Type
    - Season
    - Year
    - Area (hectares)
    - Annual Rainfall
    - Fertilizer usage
    - Pesticide usage

    ---

    **Output:**
    - Yield (tonnes/hectare)
    - Total Production (tonnes)
    - Confidence Range

    ---

    **Built with:**
    - Python 🐍
    - Scikit-learn 🤖
    - Streamlit 🌐
    - Pandas 🐼
    """)

    st.divider()
    st.markdown("🎓 Built for DRDO/ISRO Internship Project")