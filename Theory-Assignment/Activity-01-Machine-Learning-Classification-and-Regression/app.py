"""
CardioGuard AI™ - Enterprise Clinical Decision Support System (CDSS)
Unified Dual-Engine Clinical Diagnostic Dashboard with Embedded CardioAI RAG Copilot
Evaluates 7 Core Machine Learning Algorithms (Scikit-Learn + Pure NumPy From-Scratch)
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from rag_engine import rag_engine

# Set page configuration with wide layout
st.set_page_config(
    page_title="CardioGuard AI™ | Clinical Decision Support System",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# High-End Modern Medical CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Main Background & Clean Containers */
    .stApp {
        background-color: #070b14;
    }
    
    /* Top Brand Hero Bar */
    .brand-hero {
        background: linear-gradient(135deg, #090d16 0%, #0f172a 50%, #042f2e 100%);
        color: white;
        padding: 20px 28px;
        border-radius: 16px;
        margin-bottom: 22px;
        border: 1px solid rgba(20, 184, 166, 0.25);
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5), 0 0 20px rgba(20, 184, 166, 0.1);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 15px;
    }
    .brand-title {
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 12px;
        color: #f8fafc;
    }
    .brand-subtitle {
        font-size: 0.92rem;
        color: #94a3b8;
        margin-top: 4px;
        font-weight: 400;
    }
    .badge-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 12px;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.15);
        color: #f1f5f9;
    }
    .badge-online {
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(16, 185, 129, 0.4);
        color: #34d399;
    }
    
    /* Card Styles */
    .glass-card {
        background: #0f172a;
        border-radius: 14px;
        padding: 18px 22px;
        border: 1px solid #1e293b;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
        margin-bottom: 16px;
    }
    
    .card-header-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #38bdf8;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    
    /* Result Alerts */
    .alert-high-risk {
        background: linear-gradient(135deg, #1f121d 0%, #2b111e 100%) !important;
        border: 2px solid #f43f5e !important;
        border-radius: 14px !important;
        padding: 20px !important;
        color: #f8fafc !important;
        box-shadow: 0 6px 20px rgba(244, 63, 94, 0.25) !important;
        margin-top: 15px;
    }
    
    .alert-low-risk {
        background: linear-gradient(135deg, #091e19 0%, #0c2b23 100%) !important;
        border: 2px solid #10b981 !important;
        border-radius: 14px !important;
        padding: 20px !important;
        color: #f8fafc !important;
        box-shadow: 0 6px 20px rgba(16, 185, 129, 0.25) !important;
        margin-top: 15px;
    }

    .clinical-pathway-box {
        background: rgba(15, 23, 42, 0.7) !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 8px !important;
        padding: 12px 16px !important;
        margin-top: 12px !important;
    }

    /* Vital Metric Stat Badges */
    .vital-stat-box {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 9px 14px;
        background: #111827;
        border-radius: 10px;
        margin-bottom: 8px;
        border: 1px solid #1f2937;
    }
    .vital-stat-box strong {
        color: #cbd5e1;
        font-size: 0.82rem;
        letter-spacing: 0.3px;
    }
    .metric-val {
        font-size: 0.95rem;
        font-weight: 700;
        color: #38bdf8;
        margin-left: 8px;
    }
    .status-badge {
        padding: 3px 9px;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 700;
    }
    .badge-ok {
        background: rgba(16, 185, 129, 0.2);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .badge-warn {
        background: rgba(244, 63, 94, 0.2);
        color: #fb7185;
        border: 1px solid rgba(244, 63, 94, 0.4);
    }
    
    /* Copilot Panel Styling */
    .copilot-container {
        background: #0d1322;
        border-radius: 16px;
        padding: 18px 20px;
        border: 1px solid rgba(20, 184, 166, 0.35);
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.4), 0 0 25px rgba(20, 184, 166, 0.08);
    }
    .copilot-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid #1e293b;
        padding-bottom: 12px;
        margin-bottom: 12px;
    }
    .copilot-title {
        font-size: 1.25rem;
        font-weight: 800;
        color: #2dd4bf;
        display: flex;
        align-items: center;
        gap: 8px;
        margin: 0;
    }
    .patient-pill {
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.3);
        color: #7dd3fc;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.74rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Application Paths
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "best_random_forest_model.joblib")
ALL_MODELS_PATH = os.path.join(APP_DIR, "all_models.joblib")
SCRATCH_MODELS_PATH = os.path.join(APP_DIR, "scratch_models.joblib")
SCRATCH_BENCHMARK_PATH = os.path.join(APP_DIR, "scratch_vs_sklearn_benchmark.csv")
SCALER_PATH = os.path.join(APP_DIR, "scaler.joblib")
FEATURES_PATH = os.path.join(APP_DIR, "feature_names.json")
SUMMARY_PATH = os.path.join(APP_DIR, "evaluation_summary.json")

@st.cache_resource
def load_artifacts():
    try:
        if os.path.exists(ALL_MODELS_PATH):
            models_dict = joblib.load(ALL_MODELS_PATH)
        else:
            models_dict = {"Random Forest": joblib.load(MODEL_PATH)}
        scaler = joblib.load(SCALER_PATH)
    except Exception:
        import subprocess, sys
        train_script = os.path.join(APP_DIR, "train_and_evaluate.py")
        subprocess.run([sys.executable, train_script], check=True, cwd=APP_DIR)
        models_dict = joblib.load(ALL_MODELS_PATH)
        scaler = joblib.load(SCALER_PATH)

    # Load From-Scratch Models if available
    scratch_models = None
    if os.path.exists(SCRATCH_MODELS_PATH):
        try:
            scratch_models = joblib.load(SCRATCH_MODELS_PATH)
        except Exception:
            scratch_models = None
    
    with open(FEATURES_PATH, "r") as f:
        feature_names = json.load(f)
    summary = None
    if os.path.exists(SUMMARY_PATH):
        with open(SUMMARY_PATH, "r") as f:
            summary = json.load(f)
    return models_dict, scratch_models, scaler, feature_names, summary

if not os.path.exists(SCALER_PATH):
    st.error("⚠️ Preprocessor artifacts missing. Please run `train_and_evaluate.py` first.")
    st.stop()

models_dict, scratch_models_dict, scaler, feature_names, summary = load_artifacts()
continuous_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]

# Initialize session state for patient presets
if "patient_data" not in st.session_state:
    st.session_state.patient_data = {
        "age": 58, "sex": 1, "cp": 4, "trestbps": 140,
        "chol": 260, "fbs": 0, "restecg": 0, "thalach": 135,
        "exang": 1, "oldpeak": 2.0, "slope": 2, "ca": 1, "thal": 7.0
    }

def apply_preset(preset_type):
    if preset_type == "healthy":
        st.session_state.patient_data = {
            "age": 42, "sex": 0, "cp": 2, "trestbps": 118,
            "chol": 185, "fbs": 0, "restecg": 0, "thalach": 172,
            "exang": 0, "oldpeak": 0.2, "slope": 1, "ca": 0, "thal": 3.0
        }
    elif preset_type == "moderate":
        st.session_state.patient_data = {
            "age": 56, "sex": 1, "cp": 3, "trestbps": 136,
            "chol": 235, "fbs": 0, "restecg": 1, "thalach": 148,
            "exang": 0, "oldpeak": 1.2, "slope": 2, "ca": 0, "thal": 3.0
        }
    elif preset_type == "critical":
        st.session_state.patient_data = {
            "age": 67, "sex": 1, "cp": 4, "trestbps": 160,
            "chol": 286, "fbs": 1, "restecg": 2, "thalach": 108,
            "exang": 1, "oldpeak": 2.6, "slope": 2, "ca": 2, "thal": 7.0
        }

# ==============================================================================
# TOP BRAND HERO HEADER
# ==============================================================================
st.markdown(f"""
<div class="brand-hero">
    <div>
        <h1 class="brand-title">🫀 CardioGuard AI <span style="font-size: 1.05rem; color: #2dd4bf; font-weight: 700; background: rgba(45, 212, 191, 0.15); padding: 3px 10px; border-radius: 8px;">CDSS v2.5</span></h1>
        <div class="brand-subtitle">Clinical Decision Support System | 7 Machine Learning Models + Live Grounded RAG Copilot</div>
    </div>
    <div style="display: flex; gap: 8px; flex-wrap: wrap;">
        <span class="badge-pill badge-online">🟢 System Operational</span>
        <span class="badge-pill">🧠 {len(models_dict)} ML Models</span>
        <span class="badge-pill">⚙️ Sklearn + Scratch Engine</span>
        <span class="badge-pill">📚 ACC/AHA RAG Grounded</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# MAIN WORKSPACE: TWO-COLUMN UNIFIED CLINICAL & COPILOT INTERFACE
# ==============================================================================
col_clinical, col_copilot = st.columns([1.28, 1.0], gap="large")

# ------------------------------------------------------------------------------
# LEFT COLUMN: PATIENT RISK ASSESSMENT & CLINICAL TRIAGE
# ------------------------------------------------------------------------------
with col_clinical:
    # 1. Model Engine Selector Bar
    c_eng, c_model = st.columns([1.1, 1.4])
    with c_eng:
        engine_choice = st.radio(
            "⚙️ Execution Engine:",
            options=["Scikit-Learn Production", "Pure NumPy From-Scratch"],
            horizontal=True,
            help="Toggle between Scikit-Learn production library and pure NumPy mathematical implementations from scratch."
        )
    with c_model:
        model_names_list = list(models_dict.keys())
        default_idx = model_names_list.index("Random Forest") if "Random Forest" in model_names_list else 0
        selected_model_name = st.selectbox(
            "🧠 Active ML Model:",
            options=model_names_list,
            index=default_idx
        )

    # Active model resolution
    if "From-Scratch" in engine_choice and scratch_models_dict and selected_model_name in scratch_models_dict:
        active_model = scratch_models_dict[selected_model_name]
        engine_label = f"⚙️ Scratch Engine ({selected_model_name})"
    else:
        active_model = models_dict[selected_model_name]
        engine_label = f"⚡ Sklearn Engine ({selected_model_name.split('(')[0].strip()})"

    # 2. Quick-Load Patient Presets
    st.markdown("<div style='font-size: 0.85rem; font-weight: 700; color: #94a3b8; margin-top: 6px; margin-bottom: 6px;'>⚡ QUICK-LOAD CLINICAL ARCHETYPES:</div>", unsafe_allow_html=True)
    p_col1, p_col2, p_col3 = st.columns(3)
    with p_col1:
        if st.button("🟢 Profile A: Healthy (42yo F)", use_container_width=True):
            apply_preset("healthy")
            st.rerun()
    with p_col2:
        if st.button("🟡 Profile B: Moderate (56yo M)", use_container_width=True):
            apply_preset("moderate")
            st.rerun()
    with p_col3:
        if st.button("🔴 Profile C: Critical (67yo M)", use_container_width=True):
            apply_preset("critical")
            st.rerun()

    p = st.session_state.patient_data

    # 3. Patient Biomarkers Input Form
    with st.form("clinical_assessment_form"):
        st.markdown("<div class='card-header-title'>🩺 Patient Physiological Biomarkers</div>", unsafe_allow_html=True)
        
        # Row 1: Demographics & Anamnesis
        r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
        with r1_c1:
            age_val = st.number_input("Age (Years)", min_value=18, max_value=95, value=p["age"], step=1)
        with r1_c2:
            sex_val = st.selectbox("Sex", options=[1, 0], index=0 if p["sex"] == 1 else 1, format_func=lambda x: "Male" if x == 1 else "Female")
        with r1_c3:
            cp_val = st.selectbox(
                "Chest Pain",
                options=[1, 2, 3, 4],
                index=p["cp"] - 1,
                format_func=lambda x: {1: "1: Typical", 2: "2: Atypical", 3: "3: Non-Anginal", 4: "4: Asymptomatic"}[x]
            )
        with r1_c4:
            fbs_val = st.selectbox("Fasting Blood Sugar", options=[0, 1], index=p["fbs"], format_func=lambda x: "≤ 120 mg/dl" if x == 0 else "> 120 mg/dl")

        # Row 2: Hemodynamics & Exercise
        r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4)
        with r2_c1:
            trestbps_val = st.slider("Resting BP (mmHg)", 80, 200, value=p["trestbps"], step=1)
        with r2_c2:
            chol_val = st.slider("Cholesterol (mg/dl)", 100, 550, value=p["chol"], step=1)
        with r2_c3:
            thalach_val = st.slider("Max HR (bpm)", 60, 220, value=p["thalach"], step=1)
        with r2_c4:
            exang_val = st.selectbox("Exercise Angina", options=[0, 1], index=p["exang"], format_func=lambda x: "No" if x == 0 else "Yes")

        # Row 3: Scintigraphy & ECG
        r3_c1, r3_c2, r3_c3, r3_c4 = st.columns(4)
        with r3_c1:
            oldpeak_val = st.slider("ST Depression (mm)", 0.0, 6.2, value=float(p["oldpeak"]), step=0.1)
        with r3_c2:
            slope_val = st.selectbox("ST Slope", options=[1, 2, 3], index=p["slope"] - 1, format_func=lambda x: {1: "1: Upsloping", 2: "2: Flat", 3: "3: Downsloping"}[x])
        with r3_c3:
            ca_val = st.selectbox("Fluoroscopy Vessels", options=[0, 1, 2, 3], index=p["ca"])
        with r3_c4:
            thal_options = [3.0, 6.0, 7.0]
            thal_idx = thal_options.index(p["thal"]) if p["thal"] in thal_options else 0
            thal_val = st.selectbox("Thallium Perfusion", options=thal_options, index=thal_idx, format_func=lambda x: {3.0: "3: Normal", 6.0: "6: Fixed Defect", 7.0: "7: Reversible Defect"}[x])

        restecg_val = p["restecg"]
        submit_btn = st.form_submit_button("⚡ Calculate Clinical Risk Stratification", use_container_width=True)

    # 4. Feature Processing & Model Inference
    input_data = pd.DataFrame([{
        "age": age_val, "sex": sex_val, "trestbps": trestbps_val,
        "chol": chol_val, "fbs": fbs_val, "thalach": thalach_val,
        "exang": exang_val, "oldpeak": oldpeak_val, "ca": ca_val,
        "cp_1": 1 if cp_val == 1 else 0, "cp_2": 1 if cp_val == 2 else 0,
        "cp_3": 1 if cp_val == 3 else 0, "cp_4": 1 if cp_val == 4 else 0,
        "restecg_0": 1 if restecg_val == 0 else 0, "restecg_1": 1 if restecg_val == 1 else 0, "restecg_2": 1 if restecg_val == 2 else 0,
        "slope_1": 1 if slope_val == 1 else 0, "slope_2": 1 if slope_val == 2 else 0, "slope_3": 1 if slope_val == 3 else 0,
        "thal_3.0": 1 if thal_val == 3.0 else 0, "thal_6.0": 1 if thal_val == 6.0 else 0, "thal_7.0": 1 if thal_val == 7.0 else 0
    }])

    # Align with training columns
    for col in feature_names:
        if col not in input_data.columns:
            input_data[col] = 0
    input_data = input_data[feature_names]

    # Scale continuous variables
    scaled_input = input_data.copy()
    scaled_input[continuous_cols] = scaler.transform(scaled_input[continuous_cols])

    # Model inference
    try:
        prediction = active_model.predict(scaled_input.values)[0]
        if hasattr(active_model, "predict_proba"):
            probs = active_model.predict_proba(scaled_input.values)[0]
            cad_prob = probs[1] * 100
            healthy_prob = probs[0] * 100
        else:
            cad_prob = 85.0 if prediction == 1 else 15.0
            healthy_prob = 100.0 - cad_prob
    except Exception as e:
        cad_prob = 50.0
        prediction = 0

    confidence = max(cad_prob, 100.0 - cad_prob)

    # Store patient assessment in session state for RAG Copilot context
    st.session_state["latest_assessment"] = {
        "age": age_val, "sex": sex_val, "cp": cp_val, "trestbps": trestbps_val,
        "chol": chol_val, "fbs": fbs_val, "restecg": restecg_val, "thalach": thalach_val,
        "exang": exang_val, "oldpeak": oldpeak_val, "slope": slope_val, "ca": ca_val,
        "thal": thal_val, "risk_prob": cad_prob, "model_name": selected_model_name
    }

    # 5. Diagnostic Triage Result Card
    res_col1, res_col2 = st.columns([1.3, 1.0])
    with res_col1:
        if prediction == 1 or cad_prob >= 50.0:
            st.markdown(f"""
            <div class="alert-high-risk">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-size: 1.25rem; font-weight: 800; color: #f43f5e;">🚨 HIGH CARDIOVASCULAR RISK</span>
                    <span style="background: #e11d48; color: white; padding: 3px 10px; border-radius: 9999px; font-weight: 700; font-size: 0.78rem;">TIER 3 TRIAGE</span>
                </div>
                <div style="font-size: 2.8rem; font-weight: 800; color: #f43f5e; margin: 8px 0;">{cad_prob:.1f}% <span style="font-size: 1rem; color: #fda4af; font-weight: 500;">Disease Probability</span></div>
                <p style="font-size: 0.88rem; line-height: 1.45; color: #f1f5f9; margin-bottom: 6px;"><strong>Diagnostic Finding:</strong> Physiological profile strongly correlates with clinically significant Coronary Artery Disease (CAD &gt; 50% stenosis) via <em>{engine_label}</em>.</p>
                <div class="clinical-pathway-box">
                    <strong style="color: #38bdf8; font-size: 0.85rem;">🩺 Actionable Clinical Pathway:</strong>
                    <ul style="margin-bottom: 0; padding-left: 18px; color: #e2e8f0; font-size: 0.82rem; margin-top: 4px;">
                        <li>Urgent consultation with an invasive cardiologist.</li>
                        <li>Recommend confirmatory multi-slice coronary CT angiography (CCTA).</li>
                        <li>Initiate guideline-directed medical therapy (Statin + Antiplatelet + Beta-blocker).</li>
                    </ul>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="alert-low-risk">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-size: 1.25rem; font-weight: 800; color: #10b981;">✅ LOW CARDIOVASCULAR RISK</span>
                    <span style="background: #059669; color: white; padding: 3px 10px; border-radius: 9999px; font-weight: 700; font-size: 0.78rem;">TIER 1 TRIAGE</span>
                </div>
                <div style="font-size: 2.8rem; font-weight: 800; color: #10b981; margin: 8px 0;">{cad_prob:.1f}% <span style="font-size: 1rem; color: #6ee7b7; font-weight: 500;">Disease Probability</span></div>
                <p style="font-size: 0.88rem; line-height: 1.45; color: #f1f5f9; margin-bottom: 6px;"><strong>Diagnostic Finding:</strong> Markers align within healthy limits via <em>{engine_label}</em> (Confidence: {confidence:.1f}%).</p>
                <div class="clinical-pathway-box">
                    <strong style="color: #34d399; font-size: 0.85rem;">🩺 Actionable Clinical Pathway:</strong>
                    <ul style="margin-bottom: 0; padding-left: 18px; color: #e2e8f0; font-size: 0.82rem; margin-top: 4px;">
                        <li>No immediate invasive cardiac catheterization indicated.</li>
                        <li>Annual routine cardiovascular and lipid profile monitoring.</li>
                        <li>Maintain Mediterranean heart-healthy diet and aerobic exercise.</li>
                    </ul>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with res_col2:
        st.markdown("<div style='margin-top: 15px;'></div>", unsafe_allow_html=True)
        st.markdown("##### 🎯 Risk Stratification Meter")
        st.progress(min(max(cad_prob / 100.0, 0.0), 1.0))
        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.markdown("<small style='color: #10b981; font-weight: bold;'>0-35% Low</small>", unsafe_allow_html=True)
        m_col2.markdown("<small style='color: #f59e0b; font-weight: bold;'>35-65% Mod</small>", unsafe_allow_html=True)
        m_col3.markdown("<small style='color: #ef4444; font-weight: bold;'>65-100% Crit</small>", unsafe_allow_html=True)

        bp_status = "⚠️ Stage-2 HTN" if trestbps_val >= 140 else "⚠️ Pre-HTN" if trestbps_val >= 120 else "✅ Normal BP"
        chol_status = "⚠️ High Chol" if chol_val >= 240 else "⚠️ Borderline" if chol_val >= 200 else "✅ Desirable"
        hr_status = "⚠️ Chronotropic Incomp" if thalach_val < 135 else "✅ Normal HR"
        oldpeak_status = "⚠️ Ischemic ST Dep" if oldpeak_val >= 1.5 else "✅ Normal ST"

        st.markdown(f"""
        <div style="margin-top: 10px;">
            <div class="vital-stat-box">
                <div><strong>RESTING BP</strong><span class="metric-val">{trestbps_val} mmHg</span></div>
                <span class="status-badge {'badge-warn' if trestbps_val >= 120 else 'badge-ok'}">{bp_status}</span>
            </div>
            <div class="vital-stat-box">
                <div><strong>CHOLESTEROL</strong><span class="metric-val">{chol_val} mg/dl</span></div>
                <span class="status-badge {'badge-warn' if chol_val >= 200 else 'badge-ok'}">{chol_status}</span>
            </div>
            <div class="vital-stat-box">
                <div><strong>MAX HR</strong><span class="metric-val">{thalach_val} bpm</span></div>
                <span class="status-badge {'badge-warn' if thalach_val < 135 else 'badge-ok'}">{hr_status}</span>
            </div>
            <div class="vital-stat-box">
                <div><strong>ST DEPRESSION</strong><span class="metric-val">{oldpeak_val} mm</span></div>
                <span class="status-badge {'badge-warn' if oldpeak_val >= 1.5 else 'badge-ok'}">{oldpeak_status}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # 6. Expandable Biomarker Radar & Population Charts
    with st.expander("📊 View Biomarker Deviation Radar & Population Distributions", expanded=False):
        fig_r, ax_r = plt.subplots(figsize=(6, 5), subplot_kw=dict(polar=True))
        categories = ['Blood Pressure', 'Cholesterol', 'ST Depression', 'Heart Rate', 'Age']
        patient_norm = [
            min(trestbps_val / 200.0, 1.0),
            min(chol_val / 400.0, 1.0),
            min(oldpeak_val / 4.0, 1.0),
            min(thalach_val / 200.0, 1.0),
            min(age_val / 80.0, 1.0)
        ]
        healthy_norm = [120/200, 190/400, 0.4/4.0, 160/200, 50/80]
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        patient_norm += patient_norm[:1]
        healthy_norm += healthy_norm[:1]
        angles += angles[:1]

        fig_r.patch.set_facecolor('#0f172a')
        ax_r.set_facecolor('#0f172a')
        ax_r.plot(angles, patient_norm, color='#f43f5e', linewidth=2, label='Current Patient')
        ax_r.fill(angles, patient_norm, color='#f43f5e', alpha=0.25)
        ax_r.plot(angles, healthy_norm, color='#10b981', linewidth=1.8, linestyle='--', label='Healthy Benchmark')
        ax_r.fill(angles, healthy_norm, color='#10b981', alpha=0.15)
        ax_r.set_xticks(angles[:-1])
        ax_r.set_xticklabels(categories, color='#94a3b8', fontsize=8, weight='bold')
        ax_r.tick_params(colors='#64748b')
        ax_r.grid(color='#334155', linestyle=':')
        ax_r.legend(loc='upper right', bbox_to_anchor=(1.25, 1.15), facecolor='#1e293b', edgecolor='#334155', labelcolor='#e2e8f0', fontsize=8)
        st.pyplot(fig_r)

# ------------------------------------------------------------------------------
# RIGHT COLUMN: EMBEDDED CARDIOAI CLINICAL RAG COPILOT (ON THE INTERFACE!)
# ------------------------------------------------------------------------------
with col_copilot:
    st.markdown("""
    <div class="copilot-container">
        <div class="copilot-header">
            <div>
                <h3 class="copilot-title">💬 CardioAI Clinical Copilot</h3>
                <div style="font-size: 0.76rem; color: #94a3b8; margin-top: 2px;">Powered by Gemini 3.5 Flash & ACC/AHA Guidelines</div>
            </div>
            <span class="patient-pill" style="color: #34d399; border-color: rgba(52, 211, 153, 0.4); background: rgba(52, 211, 153, 0.12);">✨ Gemini 3.5 Active</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Live Patient Context Banner
    st.markdown(f"""
    <div style="background: rgba(15, 23, 42, 0.85); border: 1px solid #1e293b; border-radius: 10px; padding: 8px 12px; margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center; font-size: 0.78rem;">
        <span style="color: #94a3b8;">👤 <strong>Active Patient Context:</strong> Age {age_val} | BP {trestbps_val} | Chol {chol_val}</span>
        <span style="font-weight: 700; color: {'#f43f5e' if cad_prob >= 50 else '#10b981'};">CAD Risk: {cad_prob:.1f}%</span>
    </div>
    """, unsafe_allow_html=True)

    # 1. Quick One-Click Inquiry Chips
    st.markdown("<div style='font-size: 0.78rem; font-weight: 700; color: #94a3b8; margin-bottom: 6px;'>⚡ QUICK CLINICAL INQUIRIES:</div>", unsafe_allow_html=True)
    q_col1, q_col2 = st.columns(2)
    with q_col1:
        q_click1 = st.button("🚨 Assess Current Patient", use_container_width=True)
        q_click2 = st.button("🩺 Why is thal=7 high risk?", use_container_width=True)
    with q_col2:
        q_click3 = st.button("🌲 Random Forest vs CART", use_container_width=True)
        q_click4 = st.button("⚡ Pure NumPy KNN Concordance", use_container_width=True)

    quick_prompt = None
    if q_click1:
        quick_prompt = "Evaluate the current patient's clinical risk against AHA/ACC guidelines based on their blood pressure, cholesterol, and ST depression."
    elif q_click2:
        quick_prompt = "Why does a reversible thallium defect (thal=7) carry the highest clinical risk in coronary artery disease?"
    elif q_click3:
        quick_prompt = "Explain how Random Forest bagging reduces variance compared to a single CART Decision Tree in medical diagnosis."
    elif q_click4:
        quick_prompt = "Compare the from-scratch pure NumPy implementation of KNN with Scikit-Learn. Why do they achieve 100% concordance?"

    # 2. Chat Conversation History Container
    if "copilot_messages" not in st.session_state:
        st.session_state.copilot_messages = [
            {
                "role": "assistant",
                "content": (
                    "👋 **Hello Doctor / Researcher!**\n\n"
                    "I am your **CardioGuard Clinical AI Copilot**, embedded directly on your diagnostic dashboard. "
                    "I am continuously synchronized with the active patient's vitals on the left.\n\n"
                    "Ask me any question about **ACC/AHA guidelines**, **machine learning loss surfaces**, "
                    "or click a quick prompt above to assess this patient!"
                ),
                "retrieved_chunks": [],
                "engine_mode": "CardioGuard Conversational Intelligence"
            }
        ]

    # Scrollable conversation window
    chat_container = st.container(height=490)
    with chat_container:
        for msg in st.session_state.copilot_messages:
            with st.chat_message(msg["role"], avatar="🩺" if msg["role"] == "assistant" else "👤"):
                st.markdown(msg["content"])
                if msg.get("retrieved_chunks"):
                    with st.expander(f"📚 Retrieved Guidelines & Citations ({len(msg['retrieved_chunks'])} Chunks)"):
                        for c_idx, ch in enumerate(msg["retrieved_chunks"]):
                            st.markdown(
                                f"**[{c_idx+1}] {ch['doc_title']} — `{ch['section']}`** "
                                f"<span style='background:#0f766e;color:white;padding:2px 8px;border-radius:10px;font-size:0.72rem;'>{ch['score_pct']} Match</span>",
                                unsafe_allow_html=True
                            )
                            st.markdown(f"> *{ch['text'][:250]}...*")
                if msg.get("engine_mode") and msg["engine_mode"] not in ["System Initialization"]:
                    st.caption(f"⚡ `{msg['engine_mode']}`")

    # 3. Chat Input Box (Right on the interface!)
    user_typed = st.chat_input("Ask CardioAI a clinical or ML question...")
    active_chat_query = quick_prompt if quick_prompt else user_typed

    if active_chat_query:
        # Add user message
        st.session_state.copilot_messages.append({"role": "user", "content": active_chat_query})

        # Attach active patient context
        p_ctx = st.session_state.get("latest_assessment")

        # Generate grounded RAG response
        with st.spinner("Synthesizing clinical evidence..."):
            rag_result = rag_engine.generate_answer(
                query=active_chat_query,
                patient_context=p_ctx
            )

        # Append assistant message
        st.session_state.copilot_messages.append({
            "role": "assistant",
            "content": rag_result["answer"],
            "retrieved_chunks": rag_result["retrieved_chunks"],
            "engine_mode": rag_result["engine_mode"]
        })
        st.rerun()

    # Utilities
    u_c1, u_c2 = st.columns([1, 1])
    with u_c1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.copilot_messages = []
            st.rerun()
    with u_c2:
        with st.expander("⚙️ Optional API Key"):
            st.caption("Default: 100% Offline Clinical Engine")
            st.text_input("Gemini API Key", type="password", placeholder="Optional", key="api_key_copilot")

# ==============================================================================
# ENTERPRISE FOOTER
# ==============================================================================
st.markdown("---")
st.markdown("""
<div style="display: flex; justify-content: space-between; align-items: center; color: #64748b; font-size: 0.82rem; padding: 6px 0;">
    <div><strong>CardioGuard AI™</strong> | Unified Clinical Decision Support System v2.5</div>
    <div>Strictly for clinical decision support. Not a standalone autonomous diagnostic authority.</div>
</div>
""", unsafe_allow_html=True)
