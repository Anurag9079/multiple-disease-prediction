"""
=====================================================
Multiple Disease Prediction - Streamlit Web App
=====================================================
Run this with:  streamlit run app.py
"""

import streamlit as st
import numpy as np
import pickle
import os
from pathlib import Path

# ─────────────────────────────────────────
# PAGE CONFIGURATION (must be first Streamlit call)
# ─────────────────────────────────────────
st.set_page_config(
    page_title="MediPredict — Disease Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
# CUSTOM CSS: Modern medical UI theme
# ─────────────────────────────────────────
st.markdown("""
<style>
    /* ── Import fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Serif+Display&display=swap');

    /* ── Root variables ── */
    :root {
        --primary:   #0f4c75;
        --secondary: #1b6ca8;
        --accent:    #38b6ff;
        --success:   #00b894;
        --danger:    #d63031;
        --bg:        #f0f4f8;
        --card:      #ffffff;
        --text:      #1e2a35;
        --muted:     #637082;
    }

    /* ── Global ── */
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--text);
    }
    .stApp { background: var(--bg); }

    /* ── Hide default Streamlit header/footer ── */
    #MainMenu, footer, header { visibility: hidden; }

    /* ── Hero banner ── */
    .hero {
        background: linear-gradient(135deg, #0f4c75 0%, #1b6ca8 50%, #38b6ff 100%);
        border-radius: 20px;
        padding: 2.5rem 2rem;
        margin-bottom: 1.5rem;
        color: white;
        text-align: center;
        box-shadow: 0 10px 40px rgba(15,76,117,0.3);
    }
    .hero h1 {
        font-family: 'DM Serif Display', serif;
        font-size: 2.8rem;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero p {
        font-size: 1.05rem;
        opacity: 0.9;
        margin-top: 0.5rem;
    }

    /* ── Disease selector cards ── */
    .disease-card {
        background: white;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        cursor: pointer;
        transition: all 0.25s ease;
        border: 2px solid transparent;
        box-shadow: 0 2px 12px rgba(0,0,0,0.06);
        margin-bottom: 1rem;
    }
    .disease-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 24px rgba(0,0,0,0.12);
    }
    .disease-card .icon { font-size: 2.5rem; }
    .disease-card .name { font-weight: 600; font-size: 1.05rem; margin-top: 0.5rem; }

    /* ── Form sections ── */
    .section-header {
        background: linear-gradient(90deg, var(--primary), var(--secondary));
        color: white;
        padding: 0.8rem 1.2rem;
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.95rem;
        margin: 1.2rem 0 0.8rem 0;
        letter-spacing: 0.3px;
    }

    /* ── Predict button ── */
    .stButton > button {
        background: linear-gradient(135deg, #0f4c75, #1b6ca8) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.8rem 2rem !important;
        font-size: 1.1rem !important;
        font-weight: 600 !important;
        width: 100% !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 4px 15px rgba(15,76,117,0.4) !important;
        cursor: pointer !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(15,76,117,0.5) !important;
    }

    /* ── Result boxes ── */
    .result-positive {
        background: linear-gradient(135deg, #fff5f5, #ffe8e8);
        border: 2px solid #d63031;
        border-left: 6px solid #d63031;
        border-radius: 14px;
        padding: 1.5rem;
        text-align: center;
        animation: slideIn 0.4s ease;
    }
    .result-negative {
        background: linear-gradient(135deg, #f0fff8, #e0f9ef);
        border: 2px solid #00b894;
        border-left: 6px solid #00b894;
        border-radius: 14px;
        padding: 1.5rem;
        text-align: center;
        animation: slideIn 0.4s ease;
    }
    .result-positive h2 { color: #c0392b; font-size: 1.6rem; margin: 0; }
    .result-negative h2 { color: #00695c; font-size: 1.6rem; margin: 0; }
    .result-positive p, .result-negative p {
        font-size: 0.95rem;
        margin-top: 0.5rem;
        color: var(--muted);
    }

    @keyframes slideIn {
        from { opacity: 0; transform: translateY(10px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    /* ── Sidebar ── */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: white !important;
    }

    /* ── Input fields ── */
    .stNumberInput input, .stSelectbox select {
        border-radius: 8px !important;
        border: 1.5px solid #dde3ea !important;
        font-size: 0.9rem !important;
    }

    /* ── Info box ── */
    .info-box {
        background: #e8f4fd;
        border-left: 4px solid var(--accent);
        border-radius: 8px;
        padding: 0.8rem 1rem;
        font-size: 0.88rem;
        color: var(--primary);
        margin: 0.5rem 0;
    }

    /* ── Metric cards ── */
    .metric-row {
        display: flex;
        gap: 1rem;
        margin: 1rem 0;
        flex-wrap: wrap;
    }
    .metric-card {
        flex: 1;
        min-width: 120px;
        background: white;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 10px rgba(0,0,0,0.06);
    }
    .metric-card .val { font-size: 1.5rem; font-weight: 700; color: var(--primary); }
    .metric-card .lbl { font-size: 0.78rem; color: var(--muted); margin-top: 0.2rem; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# LOAD MODELS (cached for performance)
# ─────────────────────────────────────────
@st.cache_resource
def load_model(name):
    """Load a pre-trained model and its scaler from disk."""
    model_path  = Path(f"models/{name}_model.pkl")
    scaler_path = Path(f"models/{name}_scaler.pkl")

    if not model_path.exists():
        return None, None

    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler


# ─────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0;'>
        <div style='font-size:3rem;'>🏥</div>
        <div style='font-family: DM Serif Display, serif; font-size:1.3rem;
                    color:#0f4c75; font-weight:700;'>MediPredict</div>
        <div style='font-size:0.8rem; color:#637082; margin-top:0.3rem;'>
            AI-Powered Disease Prediction
        </div>
    </div>
    <hr style='border-color:#eee;'>
    """, unsafe_allow_html=True)

    disease = st.radio(
        "**Select Disease to Predict:**",
        options=["🩸 Diabetes", "❤️ Heart Disease", "🧠 Parkinson's Disease"],
        index=0
    )

    st.markdown("<hr style='border-color:#eee;'>", unsafe_allow_html=True)

    # ── Model status indicator ──
    st.markdown("**Model Status:**")
    for d_name, d_key in [("Diabetes", "diabetes"), ("Heart Disease", "heart"),
                           ("Parkinson's", "parkinsons")]:
        m, _ = load_model(d_key)
        icon = "🟢" if m else "🔴"
        status = "Ready" if m else "Not trained"
        st.markdown(f"{icon} {d_name}: *{status}*")

    st.markdown("<hr style='border-color:#eee;'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.78rem; color:#888; padding: 0.5rem 0;'>
    ⚠️ <b>Disclaimer:</b> This tool is for educational purposes only.
    Always consult a qualified doctor for medical decisions.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────
# HERO BANNER
# ─────────────────────────────────────────
st.markdown("""
<div class='hero'>
    <h1>🏥 MediPredict</h1>
    <p>Multiple Disease Prediction using Machine Learning &nbsp;|&nbsp;
       Final Year Project &nbsp;|&nbsp; AI-Powered Health Analytics</p>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════
# DISEASE 1: DIABETES PREDICTION PAGE
# ═══════════════════════════════════════════
if "Diabetes" in disease:
    st.markdown("## 🩸 Diabetes Prediction")
    st.markdown("""
    <div class='info-box'>
    📌 <b>About:</b> Diabetes is a chronic disease where the body cannot properly
    regulate blood sugar. Type 2 diabetes affects 422 million people worldwide.
    Early prediction can prevent serious complications.
    </div>
    """, unsafe_allow_html=True)

    model, scaler = load_model("diabetes")

    if model is None:
        st.error("⚠️ Model not found! Please run `python train_models.py` first.")
    else:
        with st.form("diabetes_form"):
            st.markdown("<div class='section-header'>📋 Patient Information</div>",
                        unsafe_allow_html=True)

            col1, col2, col3 = st.columns(3)

            with col1:
                pregnancies = st.number_input(
                    "Pregnancies",
                    min_value=0, max_value=20, value=1,
                    help="Number of times pregnant"
                )
                glucose = st.number_input(
                    "Glucose Level (mg/dL)",
                    min_value=0, max_value=300, value=110,
                    help="Plasma glucose concentration (2hr oral glucose tolerance test)"
                )
                blood_pressure = st.number_input(
                    "Blood Pressure (mm Hg)",
                    min_value=0, max_value=150, value=72,
                    help="Diastolic blood pressure"
                )

            with col2:
                skin_thickness = st.number_input(
                    "Skin Thickness (mm)",
                    min_value=0, max_value=100, value=20,
                    help="Triceps skin fold thickness"
                )
                insulin = st.number_input(
                    "Insulin Level (μU/mL)",
                    min_value=0, max_value=900, value=80,
                    help="2-hour serum insulin"
                )
                bmi = st.number_input(
                    "BMI (kg/m²)",
                    min_value=0.0, max_value=70.0, value=25.0, step=0.1,
                    help="Body Mass Index: weight(kg) / height(m)²"
                )

            with col3:
                dpf = st.number_input(
                    "Diabetes Pedigree Function",
                    min_value=0.0, max_value=3.0, value=0.5, step=0.01,
                    help="A function that scores likelihood of diabetes based on family history"
                )
                age = st.number_input(
                    "Age (years)",
                    min_value=1, max_value=120, value=33,
                    help="Age in years"
                )

                # ── Quick reference ──
                st.markdown("""
                <div style='background:#f8f9fa; border-radius:10px; padding:0.8rem;
                             font-size:0.78rem; color:#555; margin-top:0.5rem;'>
                <b>Normal Ranges:</b><br>
                🩸 Glucose: 70–100 mg/dL<br>
                💪 BMI: 18.5–24.9<br>
                💓 BP: 60–80 mm Hg
                </div>
                """, unsafe_allow_html=True)

            submitted = st.form_submit_button("🔍 Predict Diabetes Risk", use_container_width=True)

        if submitted:
            # Prepare input array in correct feature order
            input_data = np.array([[pregnancies, glucose, blood_pressure,
                                    skin_thickness, insulin, bmi, dpf, age]])
            input_scaled = scaler.transform(input_data)

            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]

            st.markdown("<br>", unsafe_allow_html=True)

            col_r1, col_r2, col_r3 = st.columns([1, 2, 1])
            with col_r2:
                if prediction == 1:
                    st.markdown(f"""
                    <div class='result-positive'>
                        <div style='font-size:3rem;'>⚠️</div>
                        <h2>Diabetic Risk Detected</h2>
                        <p>Confidence: <b>{probability[1]*100:.1f}%</b></p>
                        <p>The model indicates a <b>high probability</b> of diabetes.
                        Please consult an endocrinologist for proper diagnosis and management.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class='result-negative'>
                        <div style='font-size:3rem;'>✅</div>
                        <h2>No Diabetes Detected</h2>
                        <p>Confidence: <b>{probability[0]*100:.1f}%</b></p>
                        <p>The model indicates a <b>low probability</b> of diabetes.
                        Maintain a healthy lifestyle with balanced diet and regular exercise.</p>
                    </div>
                    """, unsafe_allow_html=True)

            # ── Risk factor analysis ──
            st.markdown("#### 📊 Your Input Summary")
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            col_m1.metric("Glucose", f"{glucose} mg/dL",
                          delta="⚠️ High" if glucose > 125 else "✅ Normal")
            col_m2.metric("BMI", f"{bmi:.1f}",
                          delta="⚠️ Overweight" if bmi > 25 else "✅ Normal")
            col_m3.metric("Blood Pressure", f"{blood_pressure} mmHg",
                          delta="⚠️ High" if blood_pressure > 80 else "✅ Normal")
            col_m4.metric("Age", f"{age} yrs",
                          delta="⚠️ Risk Age" if age > 45 else "✅ Young")


# ═══════════════════════════════════════════
# DISEASE 2: HEART DISEASE PREDICTION PAGE
# ═══════════════════════════════════════════
elif "Heart" in disease:
    st.markdown("## ❤️ Heart Disease Prediction")
    st.markdown("""
    <div class='info-box'>
    📌 <b>About:</b> Cardiovascular disease is the #1 cause of death globally,
    responsible for 17.9 million deaths per year. Machine learning can identify
    at-risk patients from clinical measurements with high accuracy.
    </div>
    """, unsafe_allow_html=True)

    model, scaler = load_model("heart")

    if model is None:
        st.error("⚠️ Model not found! Please run `python train_models.py` first.")
    else:
        with st.form("heart_form"):
            st.markdown("<div class='section-header'>📋 Clinical Measurements</div>",
                        unsafe_allow_html=True)

            col1, col2 = st.columns(2)

            with col1:
                age = st.number_input("Age", min_value=1, max_value=120, value=52,
                                      help="Patient's age in years")
                sex = st.selectbox("Sex", options=["Female (0)", "Male (1)"],
                                   help="Biological sex of patient")
                cp = st.selectbox(
                    "Chest Pain Type",
                    options=["Typical Angina (0)", "Atypical Angina (1)",
                             "Non-Anginal Pain (2)", "Asymptomatic (3)"],
                    help="Type of chest pain experienced"
                )
                trestbps = st.number_input(
                    "Resting Blood Pressure (mm Hg)",
                    min_value=80, max_value=250, value=125,
                    help="Resting blood pressure at admission"
                )
                chol = st.number_input(
                    "Serum Cholesterol (mg/dL)",
                    min_value=100, max_value=600, value=212,
                    help="Serum cholesterol in mg/dL"
                )
                fbs = st.selectbox(
                    "Fasting Blood Sugar > 120 mg/dL",
                    options=["No (0)", "Yes (1)"],
                    help="Whether fasting blood sugar exceeds 120 mg/dL"
                )
                restecg = st.selectbox(
                    "Resting ECG Results",
                    options=["Normal (0)", "ST-T Abnormality (1)", "LV Hypertrophy (2)"],
                    help="Results of resting electrocardiogram"
                )

            with col2:
                thalach = st.number_input(
                    "Max Heart Rate Achieved (bpm)",
                    min_value=60, max_value=250, value=168,
                    help="Maximum heart rate during stress test"
                )
                exang = st.selectbox(
                    "Exercise-Induced Angina",
                    options=["No (0)", "Yes (1)"],
                    help="Chest pain induced by exercise"
                )
                oldpeak = st.number_input(
                    "ST Depression (Oldpeak)",
                    min_value=0.0, max_value=10.0, value=1.0, step=0.1,
                    help="ST depression induced by exercise relative to rest"
                )
                slope = st.selectbox(
                    "Slope of Peak ST Segment",
                    options=["Upsloping (0)", "Flat (1)", "Downsloping (2)"],
                    help="Slope of the peak exercise ST segment"
                )
                ca = st.selectbox(
                    "Number of Major Vessels (0-4)",
                    options=[0, 1, 2, 3, 4],
                    help="Number of major vessels colored by flouroscopy"
                )
                thal = st.selectbox(
                    "Thalassemia",
                    options=["Normal (1)", "Fixed Defect (2)",
                             "Reversible Defect (3)", "Other (0)"],
                    help="Blood disorder affecting hemoglobin"
                )

            submitted = st.form_submit_button("🔍 Predict Heart Disease Risk", use_container_width=True)

        if submitted:
            # Extract numeric values from selectbox strings
            sex_val      = int(sex.split("(")[1].replace(")", ""))
            cp_val       = int(cp.split("(")[1].replace(")", ""))
            fbs_val      = int(fbs.split("(")[1].replace(")", ""))
            restecg_val  = int(restecg.split("(")[1].replace(")", ""))
            exang_val    = int(exang.split("(")[1].replace(")", ""))
            slope_val    = int(slope.split("(")[1].replace(")", ""))
            thal_val     = int(thal.split("(")[1].replace(")", ""))

            input_data = np.array([[age, sex_val, cp_val, trestbps, chol, fbs_val,
                                    restecg_val, thalach, exang_val, oldpeak,
                                    slope_val, ca, thal_val]])
            input_scaled = scaler.transform(input_data)

            prediction  = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]

            st.markdown("<br>", unsafe_allow_html=True)
            col_r1, col_r2, col_r3 = st.columns([1, 2, 1])
            with col_r2:
                if prediction == 1:
                    st.markdown(f"""
                    <div class='result-positive'>
                        <div style='font-size:3rem;'>💔</div>
                        <h2>Heart Disease Risk Detected</h2>
                        <p>Confidence: <b>{probability[1]*100:.1f}%</b></p>
                        <p>The model indicates a <b>significant risk</b> of heart disease.
                        Please consult a cardiologist immediately for ECG and further tests.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class='result-negative'>
                        <div style='font-size:3rem;'>❤️</div>
                        <h2>Healthy Heart Indicated</h2>
                        <p>Confidence: <b>{probability[0]*100:.1f}%</b></p>
                        <p>The model indicates a <b>low risk</b> of heart disease.
                        Keep up heart-healthy habits: exercise, diet, and stress management.</p>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("#### 📊 Key Vitals Summary")
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            col_m1.metric("Age", f"{age} yrs",
                          delta="⚠️ Risk" if age > 55 else "✅ OK")
            col_m2.metric("Cholesterol", f"{chol} mg/dL",
                          delta="⚠️ High" if chol > 200 else "✅ Normal")
            col_m3.metric("Max Heart Rate", f"{thalach} bpm",
                          delta="⚠️ Low" if thalach < 100 else "✅ Normal")
            col_m4.metric("Blood Pressure", f"{trestbps} mmHg",
                          delta="⚠️ High" if trestbps > 130 else "✅ Normal")


# ════════════════════════════════════════════════
# DISEASE 3: PARKINSON'S DISEASE PREDICTION PAGE
# ════════════════════════════════════════════════
elif "Parkinson" in disease:
    st.markdown("## 🧠 Parkinson's Disease Prediction")
    st.markdown("""
    <div class='info-box'>
    📌 <b>About:</b> Parkinson's disease affects 10 million people worldwide.
    It can be detected from biomedical voice measurements as the disease affects
    vocal cord muscle control. These measurements come from sustained phonation recordings.
    </div>
    """, unsafe_allow_html=True)

    model, scaler = load_model("parkinsons")

    if model is None:
        st.error("⚠️ Model not found! Please run `python train_models.py` first.")
    else:
        with st.form("parkinsons_form"):
            st.markdown("<div class='section-header'>🎤 Vocal Frequency Measurements</div>",
                        unsafe_allow_html=True)

            col1, col2, col3 = st.columns(3)

            with col1:
                fo      = st.number_input("MDVP: Fo (Hz) — Avg Vocal Freq",
                                          value=154.229, format="%.3f",
                                          help="Average vocal fundamental frequency")
                fhi     = st.number_input("MDVP: Fhi (Hz) — Max Vocal Freq",
                                          value=197.105, format="%.3f",
                                          help="Maximum vocal fundamental frequency")
                flo     = st.number_input("MDVP: Flo (Hz) — Min Vocal Freq",
                                          value=116.324, format="%.3f",
                                          help="Minimum vocal fundamental frequency")
                jitter_pct = st.number_input("MDVP: Jitter (%)",
                                              value=0.00662, format="%.5f",
                                              help="Frequency variation measure")
                jitter_abs = st.number_input("MDVP: Jitter (Abs)",
                                              value=0.00004, format="%.5f",
                                              help="Absolute jitter")
                rap     = st.number_input("MDVP: RAP",
                                          value=0.00401, format="%.5f",
                                          help="Relative average perturbation")
                ppq     = st.number_input("MDVP: PPQ",
                                          value=0.00317, format="%.5f",
                                          help="5-point period perturbation quotient")
                ddp     = st.number_input("Jitter: DDP",
                                          value=0.01204, format="%.5f",
                                          help="Average absolute difference of jitter")

            with col2:
                shimmer     = st.number_input("MDVP: Shimmer",
                                               value=0.02971, format="%.5f",
                                               help="Amplitude variation measure")
                shimmer_db  = st.number_input("MDVP: Shimmer (dB)",
                                               value=0.28360, format="%.5f",
                                               help="Shimmer in decibels")
                apq3        = st.number_input("Shimmer: APQ3",
                                               value=0.01552, format="%.5f",
                                               help="3-point amplitude perturbation quotient")
                apq5        = st.number_input("Shimmer: APQ5",
                                               value=0.01633, format="%.5f",
                                               help="5-point amplitude perturbation quotient")
                apq         = st.number_input("MDVP: APQ",
                                               value=0.02390, format="%.5f",
                                               help="11-point amplitude perturbation quotient")
                dda         = st.number_input("Shimmer: DDA",
                                               value=0.04656, format="%.5f",
                                               help="Average absolute differences of shimmer")

            with col3:
                nhr     = st.number_input("NHR — Noise-to-Harmonics Ratio",
                                          value=0.01966, format="%.5f",
                                          help="Ratio of noise to tonal components in voice")
                hnr     = st.number_input("HNR — Harmonics-to-Noise Ratio",
                                          value=21.033, format="%.3f",
                                          help="Ratio of harmonics to noise (higher = healthier)")
                rpde    = st.number_input("RPDE — Recurrence Period Density",
                                          value=0.41412, format="%.5f",
                                          help="Nonlinear dynamical complexity measure")
                dfa     = st.number_input("DFA — Detrended Fluctuation",
                                          value=0.68155, format="%.5f",
                                          help="Signal fractal scaling exponent")
                spread1 = st.number_input("spread1",
                                          value=-5.6842, format="%.4f",
                                          help="Nonlinear measure of fundamental freq variation")
                spread2 = st.number_input("spread2",
                                          value=0.22695, format="%.5f",
                                          help="Nonlinear measure of fundamental freq variation")
                d2      = st.number_input("D2 — Correlation Dimension",
                                          value=2.30144, format="%.5f",
                                          help="Nonlinear dynamical complexity measure")
                ppe     = st.number_input("PPE — Pitch Period Entropy",
                                          value=0.28492, format="%.5f",
                                          help="A measure of dysphonia in the voice")

            submitted = st.form_submit_button("🔍 Predict Parkinson's Risk", use_container_width=True)

        if submitted:
            input_data = np.array([[fo, fhi, flo, jitter_pct, jitter_abs, rap, ppq, ddp,
                                    shimmer, shimmer_db, apq3, apq5, apq, dda, nhr, hnr,
                                    rpde, dfa, spread1, spread2, d2, ppe]])
            input_scaled = scaler.transform(input_data)

            prediction  = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]

            st.markdown("<br>", unsafe_allow_html=True)
            col_r1, col_r2, col_r3 = st.columns([1, 2, 1])
            with col_r2:
                if prediction == 1:
                    st.markdown(f"""
                    <div class='result-positive'>
                        <div style='font-size:3rem;'>⚠️</div>
                        <h2>Parkinson's Indicators Found</h2>
                        <p>Confidence: <b>{probability[1]*100:.1f}%</b></p>
                        <p>Voice measurements suggest possible Parkinson's biomarkers.
                        Please consult a neurologist for clinical evaluation and MRI scan.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class='result-negative'>
                        <div style='font-size:3rem;'>✅</div>
                        <h2>No Parkinson's Indicators</h2>
                        <p>Confidence: <b>{probability[0]*100:.1f}%</b></p>
                        <p>Voice measurements show no significant Parkinson's biomarkers.
                        Regular health check-ups are still recommended.</p>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("#### 📊 Key Voice Metrics")
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            col_m1.metric("Avg Vocal Freq", f"{fo:.1f} Hz")
            col_m2.metric("HNR (Harmony)", f"{hnr:.1f}",
                          delta="⚠️ Low" if hnr < 15 else "✅ Normal")
            col_m3.metric("NHR (Noise)", f"{nhr:.4f}",
                          delta="⚠️ High" if nhr > 0.1 else "✅ Normal")
            col_m4.metric("Jitter (%)", f"{jitter_pct:.5f}",
                          delta="⚠️ High" if jitter_pct > 0.02 else "✅ Normal")


# ─────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align:center; color:#aaa; font-size:0.82rem; padding:1rem;
            border-top:1px solid #dde3ea; margin-top:2rem;'>
    🏥 MediPredict — Multiple Disease Prediction System &nbsp;|&nbsp;
    Built with Python, Scikit-learn & Streamlit &nbsp;|&nbsp;
    Final Year Project &nbsp;|&nbsp;
    ⚠️ For Educational Purposes Only
</div>
""", unsafe_allow_html=True)
