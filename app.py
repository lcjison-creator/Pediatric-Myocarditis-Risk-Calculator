import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.graph_objects as go

# ==========================================
# 1. Page Configuration
# ==========================================
st.set_page_config(
    page_title="Pediatric MACE Risk Calculator",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. Custom CSS for Academic Style
# ==========================================
st.markdown("""
    <style>
    /* Main container font */
    .main {
        font-family: "Segoe UI", "Roboto", "Helvetica Neue", sans-serif;
        background-color: #F8F9FA;
    }
    /* Headers */
    h1, h2, h3 {
        color: #2C3E50;
        font-family: 'Arial', sans-serif;
        font-weight: 600;
    }
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E0E0E0;
    }
    /* Button styling */
    div.stButton > button {
        width: 100%;
        background-color: #007BFF;
        color: white;
        border-radius: 6px;
        font-weight: 600;
        border: none;
        padding: 0.5rem 1rem;
    }
    div.stButton > button:hover {
        background-color: #0056b3;
    }
    /* Result card */
    .result-card {
        background-color: white;
        padding: 25px;
        border-radius: 8px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        margin-bottom: 20px;
        border: 1px solid #EAEAEA;
    }
    .metric-value {
        font-size: 36px;
        font-weight: bold;
        color: #2C3E50;
    }
    </style>
    """, unsafe_allow_html=True)


# ==========================================
# 3. Load Model
# ==========================================
@st.cache_resource
def load_model():
    try:
        model = joblib.load('myocarditis_xgb_model.pkl')
        return model
    except FileNotFoundError:
        st.error("Error: Model file 'myocarditis_xgb_model.pkl' not found.")
        return None


model = load_model()

# Feature list matches the training data exactly
FINAL_FEATURES = [
    'Temperature', 'Heart Rate', 'QRS Duration',
    'NEUT', 'Hb', 'ESR', 'ALB',
    'SCr', 'BUN', 'LDH',
    'cTnT', 'NTproBNP'
]

# ==========================================
# 4. Sidebar: Clinical Inputs
# ==========================================
st.sidebar.header("Clinical Parameters")
st.sidebar.markdown("Enter patient data below:")

with st.sidebar.form(key='risk_form'):
    # Group 1: Vital Signs
    with st.expander("1. Vital Signs", expanded=True):
        temp = st.number_input('Temperature (T, °C)', min_value=30.0, max_value=45.0, value=36.5, step=0.1)
        hr = st.number_input('Heart Rate (HR, bpm)', min_value=30, max_value=300, value=100, step=1)

    # Group 2: Routine Blood Test
    with st.expander("2. Routine Blood Test", expanded=False):
        # [UPDATED] NEUT is now Absolute Count (10^9/L), adjusted default/range
        neut = st.number_input('Absolute Neutrophil Count (NEUT, 10^9/L)', min_value=0.0, max_value=50.0, value=6.0,
                               step=0.1)

        hb = st.number_input('Hemoglobin (Hb, g/L)', min_value=0.0, max_value=250.0, value=120.0, step=1.0)
        esr = st.number_input('Erythrocyte Sedimentation Rate (ESR, mm/h)', min_value=0.0, max_value=200.0, value=10.0,
                              step=1.0)

    # Group 3: Biochemistry
    with st.expander("3. Biochemistry", expanded=False):
        alb = st.number_input('Albumin (ALB, g/L)', min_value=0.0, max_value=100.0, value=40.0, step=1.0)
        scr = st.number_input('Serum Creatinine (SCr, μmol/L)', min_value=0.0, max_value=1000.0, value=60.0, step=1.0)
        bun = st.number_input('Blood Urea Nitrogen (BUN, mmol/L)', min_value=0.0, max_value=100.0, value=4.5, step=0.1)
        ldh = st.number_input('Lactate Dehydrogenase (LDH, U/L)', min_value=0.0, max_value=5000.0, value=200.0,
                              step=1.0)

    # Group 4: Cardiac Biomarkers & ECG
    with st.expander("4. Cardiac Biomarkers & ECG", expanded=True):
        ctnt = st.number_input('Cardiac Troponin T (cTnT, ng/mL)', min_value=0.0000, max_value=50.0000, value=0.0100,
                               format="%.4f")
        ntprobnp = st.number_input('N-terminal pro-BNP (NT-proBNP, pg/mL)', min_value=0.0, max_value=100000.0,
                                   value=100.0, step=10.0)
        # QRS kept here as requested
        qrs = st.number_input('QRS Duration (QRS, ms)', min_value=0, max_value=300, value=80, step=1)

    st.markdown("<br>", unsafe_allow_html=True)
    submit_btn = st.form_submit_button(label='Calculate Risk Score')

# Prepare Input Data
input_dict = {
    'Temperature': temp, 'Heart Rate': hr, 'QRS Duration': qrs,
    'NEUT': neut, 'Hb': hb, 'ESR': esr,
    'ALB': alb, 'SCr': scr, 'BUN': bun, 'LDH': ldh,
    'cTnT': ctnt, 'NTproBNP': ntprobnp
}

# Reorder columns to strictly match the training data format
input_df = pd.DataFrame([input_dict], columns=FINAL_FEATURES)

# ==========================================
# 5. Main Content Area
# ==========================================
st.title("Pediatric Myocarditis MACE Prediction Tool")
st.markdown("""
This application predicts the risk of **Major Adverse Cardiovascular Events (MACE)** during hospitalization in pediatric patients with acute myocarditis.
""")
st.markdown("---")

if submit_btn:
    if model:
        # Prediction
        try:
            # Get probability for class 1 (MACE)
            prob_value = model.predict_proba(input_df)[0][1]
            prob_percentage = prob_value * 100

            # Risk Stratification
            # Thresholds: Low < 30%, Moderate 30-60%, High > 60%
            risk_category = "Low Risk"
            risk_color = "#28a745"  # Green

            if 0.30 <= prob_value < 0.60:
                risk_category = "Moderate Risk"
                risk_color = "#ffc107"  # Amber/Orange
            elif prob_value >= 0.60:
                risk_category = "High Risk"
                risk_color = "#dc3545"  # Red

            # --- Results Layout ---
            col1, col2 = st.columns([1, 1.2])

            # Left Column: Textual Result
            with col1:
                st.markdown('<div class="result-card">', unsafe_allow_html=True)
                st.subheader("Prediction Result")

                st.markdown(f"""
                <div style='margin-top: 10px; margin-bottom: 5px; color: #666;'>Probability of MACE:</div>
                <div class='metric-value'>{prob_percentage:.2f}%</div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div style='margin-top: 20px; font-size: 18px;'>
                    Risk Category: <b style='color: {risk_color}'>{risk_category}</b>
                </div>
                """, unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # Right Column: Visual Gauge
            with col2:
                st.markdown('<div class="result-card">', unsafe_allow_html=True)

                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prob_percentage,
                    title={'text': "Risk Probability (%)", 'font': {'size': 18}},
                    number={'suffix': "%", 'font': {'size': 20}},
                    gauge={
                        'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#333"},
                        'bar': {'color': risk_color},
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "#eee",
                        'steps': [
                            {'range': [0, 30], 'color': '#d4edda'},  # Light Green
                            {'range': [30, 60], 'color': '#fff3cd'},  # Light Orange
                            {'range': [60, 100], 'color': '#f8d7da'}  # Light Red
                        ],
                        'threshold': {
                            'line': {'color': "black", 'width': 3},
                            'thickness': 0.75,
                            'value': prob_percentage
                        }
                    }
                ))

                fig.update_layout(
                    height=280,
                    margin=dict(l=30, r=30, t=50, b=30),
                    paper_bgcolor='rgba(0,0,0,0)',
                    font={'family': "Arial"}
                )

                st.plotly_chart(fig, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Prediction Error: {str(e)}")
    else:
        st.error("Model is not loaded properly.")

else:
    # Initial State (Welcome Message)
    st.info("👈 Please input the clinical parameters in the sidebar and click 'Calculate Risk Score'.")

# ==========================================
# 6. Footer / Disclaimer
# ==========================================
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #888; font-size: 12px; font-family: Arial;'>
    <b>Disclaimer:</b> This web-based calculator is a supportive tool developed using machine learning algorithms (XGBoost). 
    It is intended for research and educational purposes only and should not be used as the sole basis for clinical decision-making. 
    <br><br>
    © 2026 Pediatric Cardiology Research Group.
    </div>
    """, unsafe_allow_html=True
)