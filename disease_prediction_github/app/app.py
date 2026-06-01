
import streamlit as st
import joblib, json, os, numpy as np, pandas as pd

st.set_page_config(
    page_title="MedPredict AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;700&display=swap');
*,*::before,*::after{box-sizing:border-box}
html,body,[class*="css"],.stApp{
    font-family:'Space Grotesk',sans-serif !important;
    background:#0F1117 !important;
    color:#E5E7EB !important;
}
#MainMenu,footer,header,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
.viewerBadge_container__1QSob{display:none !important}
.block-container{padding:0 !important;max-width:100% !important}
[data-testid="stAppViewContainer"]{background:#0F1117 !important}
[data-testid="column"]{padding:0 5px !important}

.stSlider{padding:4px 0 0 !important}
.stSlider label,
.stSlider [data-testid="stWidgetLabel"] p{
    font-family:'Space Grotesk',sans-serif !important;
    font-size:11px !important;font-weight:600 !important;
    color:#4B5563 !important;text-transform:uppercase !important;
    letter-spacing:.08em !important;margin-bottom:2px !important}
.stSlider [data-baseweb="slider"]>div>div{
    background:#1E2436 !important;height:4px !important;
    border-radius:2px !important}
.stSlider [data-baseweb="slider"]>div>div>div:first-child{
    background:linear-gradient(90deg,#6366F1,#8B5CF6) !important;
    height:4px !important;border-radius:2px !important}
.stSlider [data-baseweb="slider"] [role="slider"]{
    background:#818CF8 !important;border:2px solid #0F1117 !important;
    box-shadow:0 0 0 2px #6366F1,0 0 12px #6366F150 !important;
    width:14px !important;height:14px !important;border-radius:50% !important}

.stSelectbox label,
.stSelectbox [data-testid="stWidgetLabel"] p{
    font-family:'Space Grotesk',sans-serif !important;
    font-size:11px !important;font-weight:600 !important;
    color:#4B5563 !important;text-transform:uppercase !important;
    letter-spacing:.08em !important}
.stSelectbox>div>div{
    background:#1a1d2e !important;border:1px solid #1E2436 !important;
    border-radius:8px !important;color:#E5E7EB !important;
    font-size:13px !important;min-height:40px !important}
.stSelectbox svg{fill:#4B5563 !important}
[data-baseweb="popover"],[data-baseweb="menu"]{background:#1a1d2e !important}
[data-baseweb="menu"] li{color:#E5E7EB !important;font-size:13px !important}
[data-baseweb="menu"] li:hover{background:#1E2436 !important}

.stButton>button{
    font-family:'Space Grotesk',sans-serif !important;
    background:linear-gradient(135deg,#6366F1,#8B5CF6) !important;
    color:#fff !important;border:none !important;
    border-radius:10px !important;padding:14px 24px !important;
    font-size:13px !important;font-weight:700 !important;
    letter-spacing:.06em !important;text-transform:uppercase !important;
    width:100% !important;box-shadow:0 4px 24px #6366F140 !important;
    transition:all .2s ease !important}
.stButton>button:hover{
    box-shadow:0 8px 32px #6366F170 !important;
    transform:translateY(-1px) !important}

[data-testid="column"] .stButton>button[kind="secondary"]{
    background:transparent !important;color:#374151 !important;
    border:none !important;border-bottom:2px solid transparent !important;
    border-radius:0 !important;box-shadow:none !important;
    font-size:12px !important;height:52px !important;
    padding:0 6px !important;text-transform:none !important;
    letter-spacing:0 !important;width:100% !important}
[data-testid="column"] .stButton>button[kind="secondary"]:hover{
    background:transparent !important;color:#6B7280 !important;
    transform:none !important;box-shadow:none !important}
[data-testid="column"] .stButton>button[kind="primary"]{
    background:transparent !important;color:#818CF8 !important;
    border:none !important;border-bottom:2px solid #818CF8 !important;
    border-radius:0 !important;box-shadow:none !important;
    font-size:12px !important;font-weight:700 !important;
    height:52px !important;padding:0 6px !important;
    text-transform:none !important;letter-spacing:0 !important;
    width:100% !important}

[data-testid="metric-container"]{
    background:#1a1d2e !important;border:1px solid #1E2436 !important;
    border-radius:10px !important;padding:14px 16px !important}
[data-testid="metric-container"] label{
    color:#374151 !important;font-size:10px !important;
    text-transform:uppercase !important;letter-spacing:.08em !important;
    font-weight:600 !important}
[data-testid="metric-container"] [data-testid="stMetricValue"]{
    color:#818CF8 !important;font-size:20px !important;
    font-weight:800 !important}

.stTabs [data-baseweb="tab-list"]{
    background:#1a1d2e !important;border-radius:10px !important;
    padding:4px !important;border:1px solid #1E2436 !important}
.stTabs [data-baseweb="tab"]{
    color:#4B5563 !important;font-size:12px !important;
    font-weight:600 !important;border-radius:8px !important;
    padding:8px 16px !important;background:transparent !important}
.stTabs [aria-selected="true"]{
    background:#1E2436 !important;color:#818CF8 !important}

[data-testid="stDataFrame"]{
    background:#1a1d2e !important;border:1px solid #1E2436 !important;
    border-radius:10px !important}
hr{border-color:#1E2436 !important}
</style>
""", unsafe_allow_html=True)

BASE = "/content/drive/MyDrive/CodeAlpha_ML_Project"

@st.cache_resource(show_spinner=False)
def load_all():
    models  = {k: joblib.load(f"{BASE}/models/{k}_final_model.pkl")
               for k in ["heart","diabetes","cancer"]}
    scalers = {k: joblib.load(f"{BASE}/models/scaler_{k}.pkl")
               for k in ["heart","diabetes","cancer"]}
    with open(f"{BASE}/models/metadata.json") as f:
        meta = json.load(f)
    return models, scalers, meta

models, scalers, meta = load_all()

def section_label(text, mt=20):
    st.markdown(
        f'''<div style="font-size:10px;font-weight:700;color:#374151;
        letter-spacing:.12em;text-transform:uppercase;
        padding:{mt}px 0 10px;border-bottom:1px solid #1E2436;
        margin-bottom:14px;font-family:Space Grotesk,sans-serif">
        {text}</div>''', unsafe_allow_html=True)

def hero_banner(title, subtitle, stats, color="#818CF8"):
    stats_html = "".join([
        f'''<div style="background:#0F1117;border:1px solid #1E2436;
        border-radius:10px;padding:10px 14px;text-align:center;
        min-width:68px">
        <div style="font-size:16px;font-weight:800;color:{c};
        line-height:1;font-family:Space Grotesk,sans-serif">{v}</div>
        <div style="font-size:9px;color:#374151;text-transform:uppercase;
        letter-spacing:.08em;margin-top:4px">{l}</div></div>'''
        for v,l,c in stats])
    st.markdown(f'''
    <div style="background:linear-gradient(135deg,#141728,#1a1d2e);
    border-bottom:1px solid #1E2436;padding:20px 28px 16px;
    position:relative;overflow:hidden">
      <svg style="position:absolute;bottom:0;left:0;right:0;
      width:100%;height:60px;opacity:.08;pointer-events:none"
      viewBox="0 0 1200 60" preserveAspectRatio="none">
        <polyline points="0,30 120,30 150,8 170,52 190,30 310,30
        340,6 360,54 380,30 500,30 530,10 550,50 570,30 690,30
        720,8 740,52 760,30 880,30 910,7 930,53 950,30 1070,30
        1100,9 1120,51 1140,30 1200,30"
        stroke="{color}" stroke-width="1.5" fill="none"
        stroke-linejoin="round"/>
      </svg>
      <div style="position:absolute;right:265px;top:50%;
      transform:translateY(-50%);opacity:.05">
        <div style="width:16px;height:54px;background:#fff;
        border-radius:3px;margin:0 auto"></div>
        <div style="width:54px;height:16px;background:#fff;
        border-radius:3px;margin-top:-35px"></div>
      </div>
      <div style="display:flex;align-items:center;
      justify-content:space-between;position:relative;z-index:1">
        <div>
          <div style="font-size:20px;font-weight:800;color:#F9FAFB;
          letter-spacing:-.02em;
          font-family:Space Grotesk,sans-serif">{title}</div>
          <div style="font-size:11px;color:#374151;margin-top:4px;
          font-family:Space Grotesk,sans-serif">{subtitle}</div>
        </div>
        <div style="display:flex;gap:8px">{stats_html}</div>
      </div>
    </div>''', unsafe_allow_html=True)

def input_cards(fields):
    cards = "".join([
        f'''<div style="background:#161929;border:1px solid #1E2436;
        border-radius:10px;padding:12px 13px">
        <div style="font-size:9px;color:#374151;text-transform:uppercase;
        letter-spacing:.08em;font-weight:700;margin-bottom:5px">
        {f["label"]}</div>
        <div style="font-size:19px;font-weight:800;color:#F3F4F6;
        line-height:1;font-family:Space Grotesk,sans-serif">{f["value"]}
        <span style="font-size:10px;color:#374151;font-weight:400">
        {f["unit"]}</span></div>
        <div style="height:3px;background:#1E2436;border-radius:2px;
        margin-top:7px;overflow:hidden">
        <div style="height:3px;width:{f["pct"]}%;
        background:{f["color"]};border-radius:2px"></div>
        </div></div>''' for f in fields])
    st.markdown(
        f'''<div style="display:grid;
        grid-template-columns:repeat({len(fields)},1fr);
        gap:8px;margin-bottom:16px">{cards}</div>''',
        unsafe_allow_html=True)

def result_panels(dp, hp, is_disease, mname, acc, tnames, dkey):
    ld = tnames[0] if dkey=="cancer" else tnames[1]
    lh = tnames[1] if dkey=="cancer" else tnames[0]
    if is_disease:
        cbg="#1F0A0A";cbdr="#7F1D1D";bbg="#3B0C0C";bcol="#FCA5A5"
        btxt="⚠  DISEASE DETECTED";pcol="#F87171"
        pval=f"{dp*100:.1f}%";brbg="#3B0C0C"
        brfill="linear-gradient(90deg,#DC2626,#F87171)"
        brw=dp*100;sub=f"Confidence · {ld}"
    else:
        cbg="#071A0F";cbdr="#14532D";bbg="#052E16";bcol="#86EFAC"
        btxt="✓  LOW RISK";pcol="#4ADE80"
        pval=f"{hp*100:.1f}%";brbg="#052E16"
        brfill="linear-gradient(90deg,#16A34A,#4ADE80)"
        brw=hp*100;sub=f"Confidence · {lh}"
    info = "".join([
        f'''<div style="display:flex;justify-content:space-between;
        padding:5px 0;border-bottom:1px solid #1E2436">
        <span style="font-size:11px;color:#374151">{k}</span>
        <span style="font-size:11px;font-weight:700;color:#818CF8;
        font-family:JetBrains Mono,monospace">{v}</span></div>'''
        for k,v in [("Algorithm",mname.split()[0]),
                    ("Accuracy",f"{acc}%"),("Dataset","UCI ML"),
                    ("CV folds","5-fold"),("Tuning","GridSearchCV")]])
    st.markdown(f'''
    <div style="display:grid;
    grid-template-columns:1.5fr 1fr 0.85fr;gap:10px;margin-top:4px">
      <div style="background:linear-gradient(135deg,{cbg},{cbg}cc);
      border:1px solid {cbdr};border-radius:14px;padding:18px">
        <div style="background:{bbg};color:{bcol};display:inline-block;
        font-size:9px;font-weight:800;letter-spacing:.1em;
        text-transform:uppercase;padding:4px 12px;border-radius:100px;
        margin-bottom:12px">{btxt}</div>
        <div style="font-size:48px;font-weight:900;color:{pcol};
        line-height:1;letter-spacing:-.03em;
        font-family:Space Grotesk,sans-serif">{pval}</div>
        <div style="font-size:11px;color:#374151;margin:5px 0 10px">
        {sub}</div>
        <div style="height:5px;background:{brbg};border-radius:3px;
        overflow:hidden">
          <div style="height:5px;width:{brw:.0f}%;
          background:{brfill};border-radius:3px"></div>
        </div>
      </div>
      <div style="background:#161929;border:1px solid #1E2436;
      border-radius:14px;padding:16px">
        <div style="font-size:9px;font-weight:700;color:#374151;
        text-transform:uppercase;letter-spacing:.1em;margin-bottom:12px">
        Probability Breakdown</div>
        <div style="display:flex;justify-content:space-between;
        margin-bottom:5px">
          <span style="font-size:11px;font-weight:600;color:#F87171">
          {ld}</span>
          <span style="font-size:12px;font-weight:700;color:#F87171;
          font-family:JetBrains Mono,monospace">{dp*100:.1f}%</span>
        </div>
        <div style="height:5px;background:#1E2436;border-radius:3px;
        overflow:hidden;margin-bottom:10px">
          <div style="height:5px;width:{dp*100:.0f}%;
          background:linear-gradient(90deg,#DC2626,#F87171);
          border-radius:3px"></div>
        </div>
        <div style="display:flex;justify-content:space-between;
        margin-bottom:5px">
          <span style="font-size:11px;font-weight:600;color:#4ADE80">
          {lh}</span>
          <span style="font-size:12px;font-weight:700;color:#4ADE80;
          font-family:JetBrains Mono,monospace">{hp*100:.1f}%</span>
        </div>
        <div style="height:5px;background:#1E2436;border-radius:3px;
        overflow:hidden">
          <div style="height:5px;width:{hp*100:.0f}%;
          background:linear-gradient(90deg,#16A34A,#4ADE80);
          border-radius:3px"></div>
        </div>
      </div>
      <div style="background:#161929;border:1px solid #1E2436;
      border-radius:14px;padding:16px">
        <div style="font-size:9px;font-weight:700;color:#374151;
        text-transform:uppercase;letter-spacing:.1em;margin-bottom:10px">
        Model Info</div>
        {info}
      </div>
    </div>
    <div style="background:#161929;border:1px solid #1E2436;
    border-left:3px solid #6366F1;border-radius:8px;padding:9px 14px;
    font-size:11px;color:#374151;margin-top:10px">
    ⚕ <strong style="color:#818CF8">Medical disclaimer:</strong>
    For educational use only. Always consult a qualified physician.
    </div>''', unsafe_allow_html=True)

def predict_and_display(dkey, vals, feats):
    X     = pd.DataFrame([vals], columns=feats)
    X_sc  = scalers[dkey].transform(X)
    pred  = models[dkey].predict(X_sc)[0]
    proba = models[dkey].predict_proba(X_sc)[0]
    tnames= meta[dkey]["target_names"]
    mname = meta[dkey]["model_name"]
    acc   = meta[dkey]["accuracy"]
    is_dis= (pred==0) if dkey=="cancer" else (pred==1)
    dp    = float(proba[0] if dkey=="cancer" else proba[1])
    hp    = 1.0 - dp
    section_label("Prediction Result")
    result_panels(dp, hp, is_dis, mname, acc, tnames, dkey)

if "page" not in st.session_state:
    st.session_state.page = "heart"

nc = st.columns([1.8,1,1,1,1,1,1.2])
with nc[0]:
    st.markdown('''
    <div style="height:52px;display:flex;align-items:center;
    padding:0 24px;background:#0A0D16;
    border-bottom:1px solid #1E2436">
      <div style="display:flex;align-items:center;gap:10px">
        <div style="width:30px;height:30px;
        background:linear-gradient(135deg,#6366F1,#8B5CF6);
        border-radius:8px;display:flex;align-items:center;
        justify-content:center">
          <svg viewBox="0 0 24 24" width="16" height="16"
          fill="none" stroke="#fff" stroke-width="2.5"
          stroke-linecap="round">
            <path d="M22 12h-4l-3 9L9 3l-3 9H2"/>
          </svg>
        </div>
        <span style="font-size:15px;font-weight:800;color:#fff;
        font-family:Space Grotesk,sans-serif;
        letter-spacing:-.02em">MedPredict</span>
      </div>
    </div>''', unsafe_allow_html=True)

nav_pages = [
    ("heart",    "❤️ Heart Disease"),
    ("diabetes", "🩸 Diabetes"),
    ("cancer",   "🎗️ Breast Cancer"),
    ("metrics",  "📊 Metrics"),
    ("about",    "ℹ️ About"),
]
for i,(key,label) in enumerate(nav_pages):
    with nc[i+1]:
        active = st.session_state.page == key
        if st.button(label, key=f"nav_{key}",
                     use_container_width=True,
                     type="primary" if active else "secondary"):
            st.session_state.page = key
            st.rerun()

with nc[6]:
    st.markdown('''
    <div style="height:52px;display:flex;align-items:center;
    justify-content:flex-end;padding-right:24px;background:#0A0D16;
    border-bottom:1px solid #1E2436">
      <div style="display:flex;align-items:center;gap:6px;
      font-size:11px;font-weight:700;color:#4ADE80;
      letter-spacing:.06em;font-family:JetBrains Mono,monospace">
        <div style="width:7px;height:7px;border-radius:50%;
        background:#4ADE80;box-shadow:0 0 8px #4ADE80"></div>LIVE
      </div>
    </div>''', unsafe_allow_html=True)

page = st.session_state.page
st.markdown('<div style="padding:0 28px 40px">', unsafe_allow_html=True)

if page == "heart":
    hero_banner("Heart Disease Prediction",
        "AI-powered cardiovascular risk assessment · UCI Cleveland · XGBoost",
        [(f"{meta['heart']['accuracy']}%","Accuracy","#818CF8"),
         ("0.94","AUC","#6EE7B7"),
         ("270","Patients","#FDE68A"),
         ("13","Features","#FCA5A5")], "#818CF8")
    section_label("Patient Parameters")
    c1,c2,c3,c4 = st.columns(4)
    with c1:
        age=st.slider("Age (years)",20,80,54)
        sex=st.selectbox("Sex",["Male (1)","Female (0)"])
        cp=st.slider("Chest pain type (0-3)",0,3,1,
                     help="0=typical angina 1=atypical "
                          "2=non-anginal 3=asymptomatic")
    with c2:
        trestbps=st.slider("Resting BP (mm Hg)",80,200,130)
        chol=st.slider("Cholesterol (mg/dl)",100,600,246)
        fbs=st.selectbox("Fasting blood sugar >120",["Yes (1)","No (0)"])
    with c3:
        restecg=st.slider("Resting ECG (0-2)",0,2,0,
                          help="0=normal 1=ST-T abnormality "
                               "2=LV hypertrophy")
        thalach=st.slider("Max heart rate (bpm)",70,210,150)
        exang=st.selectbox("Exercise angina",["Yes (1)","No (0)"])
    with c4:
        oldpeak=st.slider("ST depression",0.0,6.0,1.0,step=0.1)
        slope=st.slider("Slope of ST (0-2)",0,2,1,
                        help="0=upsloping 1=flat 2=downsloping")
        ca=st.slider("Major vessels (0-3)",0,3,0)
        thal=st.slider("Thalassemia (1-3)",1,3,2,
                       help="1=normal 2=fixed 3=reversible")
    input_cards([
        {"label":"Age","value":age,"unit":"yrs",
         "pct":int((age-20)/60*100),"color":"#818CF8"},
        {"label":"Resting BP","value":trestbps,"unit":"mmHg",
         "pct":int((trestbps-80)/120*100),"color":"#6EE7B7"},
        {"label":"Cholesterol","value":chol,"unit":"mg/dl",
         "pct":int((chol-100)/500*100),"color":"#FCA5A5"},
        {"label":"Max HR","value":thalach,"unit":"bpm",
         "pct":int((thalach-70)/140*100),"color":"#FDE68A"},
        {"label":"ST Depress.","value":oldpeak,"unit":"",
         "pct":int(oldpeak/6*100),"color":"#A5F3FC"},])
    if st.button("⚡  RUN HEART DISEASE DIAGNOSIS"):
        predict_and_display("heart",
            [age,1 if "Male" in sex else 0,cp,trestbps,chol,
             1 if "Yes" in fbs else 0,restecg,thalach,
             1 if "Yes" in exang else 0,oldpeak,slope,ca,thal],
            meta["heart"]["features"])

elif page == "diabetes":
    hero_banner("Diabetes Prediction",
        "AI-powered diabetes risk assessment · Pima Indians · Gradient Boosting",
        [(f"{meta['diabetes']['accuracy']}%","Accuracy","#6EE7B7"),
         ("768","Patients","#818CF8"),
         ("8","Features","#FDE68A"),
         ("5-fold","CV","#FCA5A5")], "#6EE7B7")
    section_label("Patient Measurements")
    c1,c2,c3,c4 = st.columns(4)
    with c1:
        preg=st.slider("Pregnancies",0,17,3)
        glucose=st.slider("Glucose (mg/dl)",44,199,120,
                          help="Plasma glucose 2hr oral glucose test")
    with c2:
        bp=st.slider("Blood pressure (mm Hg)",24,122,72)
        skin=st.slider("Skin thickness (mm)",0,99,23)
    with c3:
        insulin=st.slider("Insulin (uU/ml)",0,846,79)
        bmi=st.slider("BMI",18.0,67.0,32.0,step=0.1)
    with c4:
        dpf=st.slider("Diabetes pedigree fn",0.08,2.42,0.47,step=0.01,
                      help="Genetic risk score from family history")
        age=st.slider("Age (years)",21,81,33)
    input_cards([
        {"label":"Glucose","value":glucose,"unit":"mg/dl",
         "pct":int((glucose-44)/155*100),"color":"#6EE7B7"},
        {"label":"BMI","value":bmi,"unit":"",
         "pct":int((bmi-18)/49*100),"color":"#FDE68A"},
        {"label":"Insulin","value":insulin,"unit":"uU/ml",
         "pct":int(insulin/846*100),"color":"#FCA5A5"},
        {"label":"Age","value":age,"unit":"yrs",
         "pct":int((age-21)/60*100),"color":"#A5F3FC"},
        {"label":"Pedigree","value":dpf,"unit":"",
         "pct":int(dpf/2.42*100),"color":"#C4B5FD"},])
    if st.button("⚡  RUN DIABETES DIAGNOSIS"):
        predict_and_display("diabetes",
            [preg,glucose,bp,skin,insulin,bmi,dpf,age],
            meta["diabetes"]["features"])

elif page == "cancer":
    hero_banner("Breast Cancer Prediction",
        "AI tumour classification · Wisconsin dataset · 30 features",
        [(f"{meta['cancer']['accuracy']}%","Accuracy","#F9A8D4"),
         ("569","Patients","#818CF8"),
         ("30","Features","#6EE7B7"),
         ("0.99","AUC","#FDE68A")], "#F9A8D4")
    section_label("Cell Nucleus Measurements (from biopsy)")
    feat_names=meta["cancer"]["features"]
    ranges=meta["cancer"]["feature_ranges"]
    input_vals=[]
    cols=st.columns(4)
    for i,feat in enumerate(feat_names):
        r=ranges[feat]
        val=cols[i%4].slider(feat,
            min_value=float(round(r["min"],3)),
            max_value=float(round(r["max"],3)),
            value=float(round(r["mean"],3)),
            step=float(round((r["max"]-r["min"])/100,4)))
        input_vals.append(val)
    if st.button("⚡  RUN TUMOUR CLASSIFICATION"):
        predict_and_display("cancer",input_vals,feat_names)

elif page == "metrics":
    hero_banner("Model Performance Metrics",
        "Evaluation across all 4 algorithms and 3 disease datasets",
        [("12","Models","#818CF8"),("3","Datasets","#6EE7B7"),
         ("5","CV folds","#FDE68A"),("4","Algorithms","#FCA5A5")],
        "#FDE68A")
    section_label("Accuracy At a Glance")
    c1,c2,c3,c4,c5,c6=st.columns(6)
    c1.metric("Heart · Accuracy",  f"{meta['heart']['accuracy']}%")
    c2.metric("Heart · Model",     meta['heart']['model_name'].split()[0])
    c3.metric("Diabetes · Acc.",   f"{meta['diabetes']['accuracy']}%")
    c4.metric("Diabetes · Model",  meta['diabetes']['model_name'].split()[0])
    c5.metric("Cancer · Accuracy", f"{meta['cancer']['accuracy']}%")
    c6.metric("Cancer · Model",    meta['cancer']['model_name'].split()[0])
    csv_path=f"{BASE}/data/evaluation_summary.csv"
    if os.path.exists(csv_path):
        section_label("Full Evaluation Table")
        st.dataframe(pd.read_csv(csv_path),
                     use_container_width=True,hide_index=True)
    section_label("Visualisation Plots")
    plots={"Class Distribution":f"{BASE}/plots/class_distribution.png",
           "Correlation Heatmaps":f"{BASE}/plots/correlation_heatmaps.png",
           "Feature Importance":f"{BASE}/plots/feature_importance.png",
           "Accuracy Comparison":f"{BASE}/plots/accuracy_comparison.png",
           "Tuning Results":f"{BASE}/plots/tuning_comparison.png"}
    tabs=st.tabs(list(plots.keys()))
    for tab,(name,path) in zip(tabs,plots.items()):
        with tab:
            if os.path.exists(path): st.image(path,use_column_width=True)
            else: st.info(f"{name} not found.")
    section_label("ROC Curves")
    r1,r2,r3=st.columns(3)
    for col,fn,lbl in [(r1,"roc_heart.png","❤️ Heart"),
                       (r2,"roc_diabetes.png","🩸 Diabetes"),
                       (r3,"roc_cancer.png","🎗️ Cancer")]:
        with col:
            st.markdown(f"**{lbl}**")
            p=f"{BASE}/plots/{fn}"
            if os.path.exists(p): st.image(p,use_column_width=True)
    section_label("Confusion Matrices")
    m1,m2,m3=st.columns(3)
    for col,fn,lbl in [(m1,"cm_heart.png","❤️ Heart"),
                       (m2,"cm_diabetes.png","🩸 Diabetes"),
                       (m3,"cm_cancer.png","🎗️ Cancer")]:
        with col:
            st.markdown(f"**{lbl}**")
            p=f"{BASE}/plots/{fn}"
            if os.path.exists(p): st.image(p,use_column_width=True)

elif page == "about":
    hero_banner("About MedPredict AI",
        "CodeAlpha ML Internship — Task 2: Disease Prediction from Medical Data",
        [("12","Models","#818CF8"),("3","Diseases","#6EE7B7"),
         ("4","Algorithms","#FDE68A"),("UCI","Source","#FCA5A5")],
        "#6EE7B7")
    c1,c2=st.columns(2)
    with c1:
        section_label("Project Overview")
        st.markdown("""
**MedPredict AI** is a machine learning system built as part of
the **CodeAlpha Machine Learning Internship** (Task 2).

**Diseases covered**
- ❤️ Heart Disease — UCI Cleveland (270 patients, 13 features)
- 🩸 Diabetes — Pima Indians (768 patients, 8 features)
- 🎗️ Breast Cancer — Wisconsin (569 patients, 30 features)

**Algorithms:** Logistic Regression · SVM · Random Forest · XGBoost

**Pipeline:** EDA → Preprocessing → Training → Evaluation → Tuning → UI
        """)
    with c2:
        section_label("Technical Metrics")
        r1,r2=st.columns(2)
        r1.metric("Models trained","12")
        r2.metric("Datasets","3 UCI")
        r1.metric("Heart accuracy",f"{meta['heart']['accuracy']}%")
        r2.metric("Diabetes accuracy",f"{meta['diabetes']['accuracy']}%")
        r1.metric("Cancer accuracy",f"{meta['cancer']['accuracy']}%")
        r2.metric("CV strategy","5-fold")
        section_label("Tech Stack",mt=20)
        for k,v in [("Language","Python 3.12"),("ML","scikit-learn"),
                    ("Boosting","XGBoost"),("UI","Streamlit"),
                    ("Storage","Google Drive"),("Notebook","Google Colab")]:
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;"
                f"padding:6px 0;border-bottom:1px solid #1E2436'>"
                f"<span style='font-size:12px;color:#374151'>{k}</span>"
                f"<span style='font-size:12px;font-weight:700;"
                f"color:#818CF8;font-family:JetBrains Mono,monospace'>"
                f"{v}</span></div>",unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align:center;color:#1E2436;font-size:11px;
    margin-top:48px;padding:20px 0;border-top:1px solid #1E2436">
    Built for CodeAlpha ML Internship · Educational purposes only ·
    Not for clinical use</div>""", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)
