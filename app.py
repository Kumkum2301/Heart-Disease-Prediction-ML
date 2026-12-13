import streamlit as st
import pandas as pd
import joblib
import time

# ---------- Page Configuration ----------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# ---------- Load Our Trained Model ----------
model = joblib.load("models/heart_model.pkl")
preprocessor = joblib.load("models/heart_preprocessor.pkl")

# ---------- Theme and CSS ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700;9..144,800&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --paper: #fdf4ee;
    --card: #ffffff;
    --card-border: rgba(140,30,45,0.14);
    --accent: #d7263d;
    --ink: #2a0b12;
    --text: #2b1a1d;
    --muted: #7b6569;
    --serif: 'Fraunces', Georgia, serif;
}

html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif !important;
    color: var(--text);
}

[data-testid="stAppViewContainer"] {
    background-color: var(--paper);
    background-image:
        radial-gradient(1000px 420px at 50% -80px, rgba(255,255,255,0.95), transparent 70%),
        linear-gradient(rgba(215,38,61,0.16) 1px, transparent 1px),
        linear-gradient(90deg, rgba(215,38,61,0.16) 1px, transparent 1px),
        linear-gradient(rgba(215,38,61,0.07) 1px, transparent 1px),
        linear-gradient(90deg, rgba(215,38,61,0.07) 1px, transparent 1px);
    background-size: 100% 100%, 100px 100px, 100px 100px, 20px 20px, 20px 20px;
    background-attachment: fixed;
}

[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }

.block-container {
    max-width: 860px;
    padding-top: 2.2rem;
    padding-bottom: 4rem;
}

.hero {
    text-align: center;
    padding: 2.4rem 1.5rem 1.6rem;
    margin-bottom: 1.6rem;
    border-radius: 26px;
    background:
        linear-gradient(rgba(255,255,255,0.045) 1px, transparent 1px) 0 0 / 100% 22px,
        linear-gradient(90deg, rgba(255,255,255,0.045) 1px, transparent 1px) 0 0 / 22px 100%,
        linear-gradient(145deg, #2a0b12 0%, #4a0f1c 100%);
    border: 1px solid rgba(0,0,0,0.2);
    box-shadow: 0 24px 50px rgba(74,15,28,0.35), 0 4px 0 #1a060b;
    color: #fff;
}

.heart {
    font-size: 3rem;
    display: inline-block;
    animation: beat 1.3s infinite;
    filter: drop-shadow(0 0 16px rgba(255,77,109,0.9));
}

@keyframes beat {
    0%, 100% { transform: scale(1); }
    15% { transform: scale(1.22); }
    30% { transform: scale(1); }
    45% { transform: scale(1.14); }
    60% { transform: scale(1); }
}

.hero h1 {
    margin: .3rem 0 .4rem;
    font-family: var(--serif);
    font-size: 2.3rem;
    font-weight: 800;
    color: #fff;
}

.hero p {
    color: #f0c9d0;
    margin: 0;
    font-size: 1rem;
}

.section-title {
    display: flex;
    align-items: center;
    gap: .65rem;
    font-family: var(--serif);
    font-weight: 700;
    font-size: 1.2rem;
    margin: 1.8rem 0 .8rem;
    color: var(--ink);
}

.section-title .dot {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: #fff;
    border: 2px solid var(--accent);
    box-shadow: 0 4px 0 rgba(215,38,61,0.25);
}

.section-title .line {
    flex: 1;
    height: 2px;
    background: repeating-linear-gradient(90deg, rgba(215,38,61,0.35) 0 6px, transparent 6px 12px);
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--card);
    border: 1px solid var(--card-border) !important;
    border-radius: 20px !important;
    padding: .7rem .9rem .35rem;
    box-shadow: 0 10px 28px rgba(90,20,30,0.10), 0 3px 0 rgba(215,38,61,0.12);
}

label, [data-testid="stWidgetLabel"] p {
    color: var(--muted) !important;
    font-weight: 600 !important;
    font-size: .84rem !important;
}

[data-baseweb="select"] > div,
[data-baseweb="input"],
[data-baseweb="input"] > div,
[data-baseweb="base-input"] {
    background: #fff8f5 !important;
    border: 1.5px solid rgba(140,30,45,0.2) !important;
    border-radius: 12px !important;
    color: var(--text) !important;
}

[data-baseweb="select"] svg {
    fill: var(--accent) !important;
}

[data-testid="stNumberInput"] button {
    background: rgba(215,38,61,0.08) !important;
    color: var(--accent) !important;
}

.stButton {
    margin-top: 1.8rem;
}

.stButton > button {
    width: 100%;
    padding: 1rem 1.5rem;
    font-family: var(--serif);
    font-size: 1.15rem;
    font-weight: 700;
    color: #fff !important;
    border: none !important;
    border-radius: 16px;
    background: linear-gradient(135deg, #d7263d 0%, #f46036 100%);
    box-shadow: 0 6px 0 #8f1424, 0 16px 30px rgba(215,38,61,0.35);
}

.stButton > button:hover {
    filter: brightness(1.08);
    color: #fff !important;
}

[data-testid="stAlert"] {
    border-radius: 20px !important;
    padding: 1.3rem 1.5rem !important;
}

.footer {
    text-align: center;
    color: var(--muted);
    font-size: .8rem;
    margin-top: 2.5rem;
}

.ecg {
    width: 100%;
    max-width: 520px;
    height: 60px;
    margin: .6rem auto 0;
    display: block;
}

.ecg path {
    fill: none;
    stroke: #5dff9a;
    stroke-width: 2.5;
    stroke-linecap: round;
    stroke-linejoin: round;
    stroke-dasharray: 700;
    stroke-dashoffset: 700;
    filter: drop-shadow(0 0 6px rgba(93,255,154,0.9));
    animation: draw 3s linear infinite;
}

@keyframes draw {
    0% { stroke-dashoffset: 700; }
    70%, 100% { stroke-dashoffset: 0; }
}

.tiles {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: .8rem;
    margin-top: .4rem;
}

.tile {
    background: var(--card);
    border: 1px solid var(--card-border);
    border-radius: 18px;
    padding: .9rem .6rem;
    text-align: center;
    box-shadow: 0 8px 20px rgba(90,20,30,0.09);
}

.tile .ic { font-size: 1.4rem; }

.tile .val {
    font-family: var(--serif);
    font-size: 1.5rem;
    font-weight: 800;
    color: var(--ink);
}

.tile .lbl {
    font-size: .75rem;
    color: var(--muted);
    font-weight: 600;
    margin-bottom: .35rem;
}

.badge {
    display: inline-block;
    padding: .15rem .65rem;
    border-radius: 999px;
    font-size: .68rem;
    font-weight: 700;
}

.b-ok { background: #e5f6ec; color: #146c3a; }
.b-mid { background: #fff2d1; color: #8a5a00; }
.b-bad { background: #fde3e8; color: #a3112a; }

.gauge-card {
    margin-top: 1rem;
    text-align: center;
    padding: 1.4rem 1rem;
    border-radius: 22px;
    border: 1px solid var(--card-border);
    background: var(--card);
    box-shadow: 0 12px 30px rgba(90,20,30,0.12);
}

.gauge-card svg {
    width: 100%;
    max-width: 360px;
}

.gauge-num {
    font-family: var(--serif);
    font-size: 2.8rem;
    font-weight: 800;
}

.gauge-sub {
    color: var(--muted);
    font-size: .85rem;
}

.tips {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: .8rem;
    margin-top: 1rem;
}

.tip {
    background: var(--card);
    border: 1px solid var(--card-border);
    border-radius: 18px;
    padding: 1rem;
    font-size: .85rem;
    color: var(--muted);
}

.tip b {
    display: block;
    font-family: var(--serif);
    color: var(--ink);
    margin: .3rem 0 .2rem;
    font-size: 1rem;
}

.note {
    text-align: center;
    color: var(--muted);
    font-size: .75rem;
    margin-top: 1.2rem;
}

@media (max-width: 640px) {
    .tiles { grid-template-columns: repeat(2, 1fr); }
    .tips { grid-template-columns: 1fr; }
    .hero h1 { font-size: 1.6rem; }
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}
</style>
""", unsafe_allow_html=True)


# ---------- Section Helper ----------
def section(icon, title):
    st.markdown(
        f'<div class="section-title"><span class="dot">{icon}</span>{title}<span class="line"></span></div>',
        unsafe_allow_html=True
    )


# ---------- Hero ----------
st.markdown("""
<div class="hero">
    <div class="heart">❤️</div>
    <h1>Heart Disease Prediction</h1>
    <p>Enter your health details for an experimental ML prediction</p>
    <svg class="ecg" viewBox="0 0 520 60" preserveAspectRatio="none">
        <path d="M0 30 H130 L145 30 L158 8 L174 54 L190 20 L202 30 H300 L315 30 L328 10 L344 52 L360 22 L372 30 H520"/>
    </svg>
</div>
""", unsafe_allow_html=True)


# ---------- Personal Details ----------
section("👤", "Personal Details")

with st.container(border=True):
    age = st.slider("Age", 18, 100, 40)

    c1, c2 = st.columns(2)

    with c1:
        sex = st.selectbox("Sex", ["M", "F"])

    with c2:
        chest_pain = st.selectbox(
            "Chest Pain Type",
            ["ATA", "NAP", "TA", "ASY"]
        )


# ---------- Vitals ----------
section("🩺", "Vitals & Blood Tests")

with st.container(border=True):
    c1, c2, c3 = st.columns(3)

    with c1:
        resting_bp = st.number_input(
            "Resting Blood Pressure",
            min_value=0, max_value=250, value=120
        )

    with c2:
        cholesterol = st.number_input(
            "Cholesterol",
            min_value=0, max_value=600, value=200
        )

    with c3:
        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL", [0, 1]
        )


# ---------- Heart Tests ----------
section("📈", "Heart & Exercise Tests")

with st.container(border=True):
    c1, c2 = st.columns(2)

    with c1:
        resting_ecg = st.selectbox(
            "Resting ECG", ["Normal", "ST", "LVH"]
        )

    with c2:
        exercise_angina = st.selectbox(
            "Exercise-Induced Angina", ["N", "Y"]
        )

    max_hr = st.slider("Maximum Heart Rate", 50, 250, 150)

    oldpeak = st.number_input(
        "Oldpeak (ST Depression)",
        min_value=-5.0,
        max_value=10.0,
        value=0.0,
        step=0.1
    )

    st_slope = st.selectbox(
        "ST Slope", ["Up", "Flat", "Down"]
    )


# ---------- Live Summary ----------
def badge(text, level):
    return f'<span class="badge b-{level}">{text}</span>'


bp_b = (
    badge("Normal", "ok") if resting_bp < 120
    else badge("Elevated", "mid") if resting_bp < 140
    else badge("High", "bad")
)

ch_b = (
    badge("Desirable", "ok") if cholesterol < 200
    else badge("Borderline", "mid") if cholesterol < 240
    else badge("High", "bad")
)

section("📊", "Your Summary")

st.markdown(f"""
<div class="tiles">
    <div class="tile">
        <div class="ic">🩸</div>
        <div class="lbl">Blood Pressure</div>
        <div class="val">{resting_bp}</div>
        {bp_b}
    </div>
    <div class="tile">
        <div class="ic">🧪</div>
        <div class="lbl">Cholesterol</div>
        <div class="val">{cholesterol}</div>
        {ch_b}
    </div>
    <div class="tile">
        <div class="ic">💓</div>
        <div class="lbl">Max Heart Rate</div>
        <div class="val">{max_hr}</div>
    </div>
    <div class="tile">
        <div class="ic">📉</div>
        <div class="lbl">Oldpeak</div>
        <div class="val">{oldpeak:.1f}</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ---------- Prediction ----------
if st.button("❤️ Predict Heart Disease", use_container_width=True):

    input_data = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "ChestPainType": chest_pain,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "RestingECG": resting_ecg,
        "MaxHR": max_hr,
        "ExerciseAngina": exercise_angina,
        "Oldpeak": oldpeak,
        "ST_Slope": st_slope
    }])

    with st.spinner("Analyzing your data..."):
        processed_data = preprocessor.transform(input_data)
        time.sleep(0.8)

        prediction = model.predict(processed_data)[0]

        probabilities = model.predict_proba(processed_data)[0]
        positive_index = list(model.classes_).index(1)
        probability = float(probabilities[positive_index])

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    if prediction == 1:
        st.error("⚠️ Model Prediction: Heart Disease")
    else:
        st.success("✅ Model Prediction: No Heart Disease")

    # Probability gauge
    angle = -90 + probability * 180

    color = (
        "#22c55e" if probability < 0.35
        else "#facc15" if probability < 0.65
        else "#ff4d6d"
    )

    st.markdown(f"""
    <div class="gauge-card">
        <svg viewBox="0 0 200 120">
            <defs>
                <linearGradient id="g" x1="0" x2="1">
                    <stop offset="0" stop-color="#22c55e"/>
                    <stop offset=".5" stop-color="#facc15"/>
                    <stop offset="1" stop-color="#ff3b5c"/>
                </linearGradient>
            </defs>
            <path d="M20 100 A80 80 0 0 1 180 100"
                fill="none" stroke="url(#g)" stroke-width="14"
                stroke-linecap="round"/>
            <g transform="rotate({angle} 100 100)">
                <line x1="100" y1="100" x2="100" y2="34"
                    stroke="#2a0b12" stroke-width="3.5"
                    stroke-linecap="round"/>
            </g>
            <circle cx="100" cy="100" r="8" fill="#2a0b12"/>
            <circle cx="100" cy="100" r="3.5" fill="{color}"/>
        </svg>
        <div class="gauge-num" style="color:{color}">
            {probability * 100:.1f}%
        </div>
        <div class="gauge-sub">
            Random Forest model probability for class 1
        </div>
    </div>

    <div class="tips">
        <div class="tip">
            🥗<b>Heart-Healthy Food</b>
            Follow a balanced diet and discuss dietary needs with a professional.
        </div>
        <div class="tip">
            🏃<b>Stay Active</b>
            Follow physical activity advice appropriate to your health.
        </div>
        <div class="tip">
            🩺<b>Regular Checkups</b>
            Consult a qualified healthcare professional for heart health concerns.
        </div>
    </div>

    <div class="note">
        This is an experimental machine-learning prediction, not a medical diagnosis.
        The probability is not a clinically validated personal risk score.
    </div>
    """, unsafe_allow_html=True)


# ---------- Footer ----------
st.markdown(
    '<div class="footer">Heart Disease Prediction | Machine Learning Project</div>',
    unsafe_allow_html=True
)