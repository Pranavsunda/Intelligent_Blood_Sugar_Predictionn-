import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Patch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import shap

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(page_title="Blood Sugar Prediction", layout="wide")

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
body, .stApp { background: linear-gradient(135deg, #eef2ff, #f1f5f9); }
h1 { text-align: center; font-weight: 800; color: #1e293b; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #1e293b, #0f172a) !important; }
[data-testid="stSidebar"] * { color: white !important; }
[data-testid="stSidebar"] div[data-baseweb="select"] > div { background-color: white !important; }
[data-testid="stSidebar"] div[data-baseweb="select"] span,
[data-testid="stSidebar"] div[data-baseweb="select"] div { color: #1e293b !important; }
[data-testid="stSidebar"] input[type="number"] {
    background-color: white !important; color: #1e293b !important;
    border-radius: 8px; font-size: 16px; font-weight: 700;
}
[data-baseweb="menu"] li, [role="option"] { color: #1e293b !important; background-color: white !important; }
[role="option"]:hover { background-color: #eef2ff !important; }
.stButton > button { background: linear-gradient(45deg, #2563eb, #4f46e5); color: white; border-radius: 12px; height: 45px; width: 100%; font-size: 18px; border: none; font-weight: 700; }
.card { background: white; padding: 20px; border-radius: 15px; box-shadow: 0px 6px 15px rgba(0,0,0,0.1); margin-bottom: 20px; }
.patient-card { background: linear-gradient(135deg, #1e293b, #0f172a); padding: 20px 24px; border-radius: 15px; margin-bottom: 20px; border-left: 5px solid #2563eb; }
[data-testid="metric-container"] { background: linear-gradient(135deg, #1e293b, #0f172a); border-radius: 12px; padding: 16px 20px; }
[data-testid="metric-container"] label { color: #94a3b8 !important; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { color: #38bdf8 !important; font-size: 28px !important; font-weight: 900 !important; }
h2, h3 { color: #1e293b; font-weight: 700; }
hr { border-color: #e2e8f0; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<h1>🧠 Intelligent Blood Sugar Prediction Using Hybrid Ensemble ML (RF + XGBoost + SVM)</h1>
""", unsafe_allow_html=True)
st.write("Hybrid Machine Learning based Clinical Diabetes Risk Assessment with SHAP Explainability")
st.markdown("---")

# ─────────────────────────────────────────────
# LOAD & TRAIN
# ─────────────────────────────────────────────
@st.cache_data
def load_data_and_train():
    raw_df = pd.read_csv("diabetes_prediction_dataset.csv")
    raw_df.index = raw_df.index + 1
    raw_df.index.name = "S.No"

    df = raw_df.copy()
    le_gender = LabelEncoder()
    le_smoke  = LabelEncoder()
    df["gender"]          = le_gender.fit_transform(df["gender"])
    df["smoking_history"] = le_smoke.fit_transform(df["smoking_history"])

    X = df.drop("diabetes", axis=1)
    y = df["diabetes"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    rf_model = RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_split=5,
        random_state=42, n_jobs=-1
    )
    xgb_model = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric="logloss",
        random_state=42, n_jobs=-1
    )
    svm_model = SVC(
        kernel="rbf", C=1.0, gamma="scale",
        probability=True, random_state=42
    )
    hybrid_model = VotingClassifier(
        estimators=[
            ("RandomForest", rf_model),
            ("XGBoost",      xgb_model),
            ("SVM",          svm_model),
        ],
        voting="soft", weights=[1, 1, 1]
    )
    hybrid_model.fit(X_train_s, y_train)

    rf_fitted  = hybrid_model.estimators_[0]
    xgb_fitted = hybrid_model.estimators_[1]
    svm_fitted = hybrid_model.estimators_[2]

    rf_acc  = accuracy_score(y_test, rf_fitted.predict(X_test_s))
    xgb_acc = accuracy_score(y_test, xgb_fitted.predict(X_test_s))
    svm_acc = accuracy_score(y_test, svm_fitted.predict(X_test_s))
    hyb_acc = accuracy_score(y_test, hybrid_model.predict(X_test_s))

    X_test_df = pd.DataFrame(X_test_s[:500], columns=X.columns)
    explainer = shap.Explainer(xgb_fitted, X_test_df)
    shap_exp  = explainer(X_test_df)
    shap_vals = shap_exp.values

    return (
        hybrid_model, rf_fitted, xgb_fitted, svm_fitted,
        scaler, X.columns.tolist(),
        X_test_s[:500], shap_vals, X.columns.tolist(),
        rf_acc, xgb_acc, svm_acc, hyb_acc,
        raw_df, le_gender, le_smoke
    )

with st.spinner("Training hybrid model (RF + XGBoost + SVM) … ~60 s on first load"):
    (
        hybrid_model, rf_fitted, xgb_fitted, svm_fitted,
        scaler, feature_cols,
        X_shap, shap_vals, shap_cols,
        rf_acc, xgb_acc, svm_acc, hyb_acc,
        raw_df, le_gender, le_smoke
    ) = load_data_and_train()

total_patients = len(raw_df)

# ─────────────────────────────────────────────
# SIDEBAR — S.No INPUT ONLY
# ─────────────────────────────────────────────
st.sidebar.header("🩺 Patient Lookup")
st.sidebar.markdown(f"""
<div style='background:#0f172a;padding:12px;border-radius:10px;
     border:1px solid #2563eb;margin-bottom:12px;text-align:center;'>
  <span style='color:#94a3b8;font-size:13px;'>Total Patients in Dataset</span><br>
  <span style='color:#38bdf8;font-size:26px;font-weight:900;'>{total_patients:,}</span>
</div>""", unsafe_allow_html=True)

patient_sno = st.sidebar.number_input(
    "Enter Patient S.No", min_value=1, max_value=total_patients, value=1, step=1
)

# ── Auto-fill all fields from dataset ─────────────────────────────────
patient_row     = raw_df.loc[patient_sno]
gender          = patient_row["gender"]
age             = int(patient_row["age"])
hypertension    = int(patient_row["hypertension"])
heart_disease   = int(patient_row["heart_disease"])
smoking_history = patient_row["smoking_history"]
bmi             = float(patient_row["bmi"])
hba1c           = float(patient_row["HbA1c_level"])
glucose         = int(patient_row["blood_glucose_level"])
actual_label    = int(patient_row["diabetes"])

st.sidebar.markdown("---")
st.sidebar.markdown("**📋 Auto-filled Patient Data:**")
fields = {
    "👤 Gender":          gender,
    "🎂 Age":             f"{age} yrs",
    "💉 Hypertension":    "Yes" if hypertension else "No",
    "❤️ Heart Disease":   "Yes" if heart_disease else "No",
    "🚬 Smoking":         smoking_history,
    "⚖️ BMI":             f"{bmi:.1f}",
    "🩸 HbA1c":           f"{hba1c:.1f}",
    "🍬 Glucose":         f"{glucose}",
    "🏷 Actual Label":    "Diabetic" if actual_label else "Non-Diabetic",
}
for label, val in fields.items():
    color = "#ef4444" if (label == "🏷 Actual Label" and actual_label) else \
            "#22c55e" if (label == "🏷 Actual Label") else "#f1f5f9"
    st.sidebar.markdown(
        f"<div style='display:flex;justify-content:space-between;padding:4px 0;"
        f"border-bottom:1px solid #1e3a5f;'>"
        f"<span style='color:#94a3b8;font-size:12px;'>{label}</span>"
        f"<span style='color:{color};font-size:12px;font-weight:700;'>{val}</span></div>",
        unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.info("⚡ Change S.No to load a different patient instantly.")

# ─────────────────────────────────────────────
# ENCODE INPUT
# ─────────────────────────────────────────────
gender_enc = le_gender.transform([gender])[0]
smoke_enc  = le_smoke.transform([smoking_history])[0]

input_data = pd.DataFrame([[
    gender_enc, age, hypertension, heart_disease,
    smoke_enc, bmi, hba1c, glucose
]], columns=feature_cols)
input_scaled = scaler.transform(input_data)

# ─────────────────────────────────────────────
# PATIENT BANNER
# ─────────────────────────────────────────────
st.markdown(f"""
<div class="patient-card">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
    <div><span style="color:#94a3b8;font-size:13px;">PATIENT</span><br>
    <span style="color:white;font-size:22px;font-weight:900;">S.No — {patient_sno}</span></div>
    <div style="text-align:center;"><span style="color:#94a3b8;font-size:12px;">GENDER</span><br>
    <span style="color:#38bdf8;font-size:16px;font-weight:700;">{gender}</span></div>
    <div style="text-align:center;"><span style="color:#94a3b8;font-size:12px;">AGE</span><br>
    <span style="color:#38bdf8;font-size:16px;font-weight:700;">{age} yrs</span></div>
    <div style="text-align:center;"><span style="color:#94a3b8;font-size:12px;">BMI</span><br>
    <span style="color:#38bdf8;font-size:16px;font-weight:700;">{bmi:.1f}</span></div>
    <div style="text-align:center;"><span style="color:#94a3b8;font-size:12px;">HbA1c</span><br>
    <span style="color:#38bdf8;font-size:16px;font-weight:700;">{hba1c:.1f}</span></div>
    <div style="text-align:center;"><span style="color:#94a3b8;font-size:12px;">GLUCOSE</span><br>
    <span style="color:#38bdf8;font-size:16px;font-weight:700;">{glucose}</span></div>
    <div style="text-align:center;"><span style="color:#94a3b8;font-size:12px;">HYPERTENSION</span><br>
    <span style="color:{'#ef4444' if hypertension else '#22c55e'};font-size:16px;font-weight:700;">
    {"Yes" if hypertension else "No"}</span></div>
    <div style="text-align:center;"><span style="color:#94a3b8;font-size:12px;">HEART DISEASE</span><br>
    <span style="color:{'#ef4444' if heart_disease else '#22c55e'};font-size:16px;font-weight:700;">
    {"Yes" if heart_disease else "No"}</span></div>
    <div style="text-align:center;"><span style="color:#94a3b8;font-size:12px;">ACTUAL LABEL</span><br>
    <span style="color:{'#ef4444' if actual_label else '#22c55e'};font-size:16px;font-weight:700;">
    {"Diabetic" if actual_label else "Non-Diabetic"}</span></div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PREDICTIONS
# ─────────────────────────────────────────────
prob_hybrid = hybrid_model.predict_proba(input_scaled)[0][1] * 100
prob_rf     = rf_fitted.predict_proba(input_scaled)[0][1]   * 100
prob_xgb    = xgb_fitted.predict_proba(input_scaled)[0][1]  * 100
prob_svm    = svm_fitted.predict_proba(input_scaled)[0][1]  * 100
model_class = int(hybrid_model.predict(input_scaled)[0])

st.subheader("🎯 Live Risk Assessment")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="card" style="background:#1e293b;text-align:center;padding:28px;">
        <div style="color:#94a3b8;font-size:15px;margin-bottom:8px;">🌳 Random Forest</div>
        <div style="color:#38bdf8;font-size:58px;font-weight:900;line-height:1;">{prob_rf:.1f}%</div>
        <div style="color:#94a3b8;font-size:13px;margin-top:8px;">Diabetes Probability</div>
    </div>""", unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="card" style="background:#1e293b;text-align:center;padding:28px;">
        <div style="color:#94a3b8;font-size:15px;margin-bottom:8px;">⚡ XGBoost</div>
        <div style="color:#f59e0b;font-size:58px;font-weight:900;line-height:1;">{prob_xgb:.1f}%</div>
        <div style="color:#94a3b8;font-size:13px;margin-top:8px;">Diabetes Probability</div>
    </div>""", unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="card" style="background:#1e293b;text-align:center;padding:28px;">
        <div style="color:#94a3b8;font-size:15px;margin-bottom:8px;">🔷 SVM</div>
        <div style="color:#a78bfa;font-size:58px;font-weight:900;line-height:1;">{prob_svm:.1f}%</div>
        <div style="color:#94a3b8;font-size:13px;margin-top:8px;">Diabetes Probability</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Compute manual values early so diff box can show here
rf_p1_pre   = rf_fitted.predict_proba(input_scaled)[0][1]
xgb_p1_pre  = xgb_fitted.predict_proba(input_scaled)[0][1]
svm_p1_pre  = svm_fitted.predict_proba(input_scaled)[0][1]
rf_man_pre  = round(rf_p1_pre,  2)
xgb_man_pre = round(xgb_p1_pre, 2)
svm_man_pre = round(svm_p1_pre, 2)
manual_pre  = (rf_man_pre + xgb_man_pre + svm_man_pre) / 3
diff_pre    = abs(round(manual_pre * 100, 2) - prob_hybrid)

# Hybrid result — centered with difference box beside it
if prob_hybrid >= 80:   risk_label, risk_color, bg_color = "⚠ VERY HIGH RISK", "#ef4444", "#450a0a"
elif prob_hybrid >= 60: risk_label, risk_color, bg_color = "⚠ HIGH RISK",      "#f97316", "#431407"
elif prob_hybrid >= 40: risk_label, risk_color, bg_color = "MODERATE RISK",    "#eab308", "#422006"
elif prob_hybrid >= 20: risk_label, risk_color, bg_color = "LOW RISK",         "#22c55e", "#052e16"
else:                   risk_label, risk_color, bg_color = "VERY LOW RISK",    "#10b981", "#022c22"
verdict_color = "#10b981" if model_class == actual_label else "#f97316"
verdict_text  = "✅ Matches Actual Label" if model_class == actual_label else "⚠ Differs from Actual Label"

hc1, hc2, hc3 = st.columns([1, 1, 1])
with hc2:
    st.markdown(f"""
    <div class="card" style="background:{bg_color};text-align:center;padding:32px;
         border:3px solid {risk_color};">
        <div style="color:#cbd5e1;font-size:15px;margin-bottom:8px;">🤝 Hybrid Ensemble (RF + XGBoost + SVM)</div>
        <div style="color:{risk_color};font-size:68px;font-weight:900;line-height:1;">{prob_hybrid:.1f}%</div>
        <div style="color:{risk_color};font-size:18px;font-weight:800;margin-top:12px;
             letter-spacing:2px;">{risk_label}</div>
        <div style="color:{verdict_color};font-size:13px;margin-top:8px;font-weight:600;">{verdict_text}</div>
    </div>""", unsafe_allow_html=True)

with hc3:
    st.markdown(f"""
    <div class="card" style="background:#1e293b;text-align:center;padding:28px;
         border:2px solid #f97316;margin-top:4px;">
        <div style="color:#94a3b8;font-size:13px;margin-bottom:8px;">🧮 Manual Calculation</div>
        <div style="color:#f97316;font-size:52px;font-weight:900;line-height:1;">{round(manual_pre*100,2):.2f}%</div>
        <div style="color:#94a3b8;font-size:12px;margin-top:8px;">Manual Probability</div>
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# ─────────────────────────────────────────────
# DIET
# ─────────────────────────────────────────────
st.subheader("🥗 Recommended Diet")
c1, c2 = st.columns(2)
with c1:
    if prob_hybrid >= 60:
        st.markdown("""<div class="card"><b>✅ Recommended Foods</b><br><br>
        ✔ Spinach &amp; leafy greens<br>✔ Broccoli &amp; cruciferous vegetables<br>
        ✔ Oats &amp; whole grains<br>✔ Brown rice<br>✔ Nuts &amp; seeds<br>
        ✔ Legumes (lentils, chickpeas)</div>""", unsafe_allow_html=True)
    else:
        st.markdown("""<div class="card"><b>✅ Recommended Foods</b><br><br>
        ✔ Balanced mixed diet<br>✔ Seasonal fruits and vegetables<br>
        ✔ Whole grains<br>✔ Regular physical exercise<br>
        ✔ Adequate sleep (7–8 hrs)<br>✔ Hydration — 2–3 L water/day</div>""", unsafe_allow_html=True)
with c2:
    if prob_hybrid >= 60:
        st.markdown("""<div class="card"><b>❌ Foods to Avoid</b><br><br>
        ❌ Sugary drinks &amp; sodas<br>❌ Processed / ultra-processed foods<br>
        ❌ White rice &amp; refined carbs<br>❌ Saturated &amp; trans fats<br>
        ❌ High-sugar snacks &amp; desserts<br>❌ Alcohol in excess</div>""", unsafe_allow_html=True)
    else:
        st.markdown("""<div class="card"><b>💡 Lifestyle Tips</b><br><br>
        ✔ 30 min moderate exercise daily<br>✔ Annual blood glucose check<br>
        ✔ Maintain healthy BMI<br>✔ Limit processed sugar<br>
        ✔ Manage stress levels<br>✔ Stay hydrated</div>""", unsafe_allow_html=True)

st.markdown("---")

# ─────────────────────────────────────────────
# SHAP PATIENT LEVEL
# ─────────────────────────────────────────────
st.subheader("🔬 SHAP Explanation — Why this risk score?")
input_df_shap  = pd.DataFrame(input_scaled, columns=feature_cols)
explainer_live = shap.Explainer(xgb_fitted, input_df_shap)
shap_exp_live  = explainer_live(input_df_shap)
sv_patient     = shap_exp_live.values[0]
base_val       = float(shap_exp_live.base_values[0])
sorted_idx = np.argsort(np.abs(sv_patient))[::-1]
top_idx    = sorted_idx[:min(8, len(sorted_idx))]

fig_wf, ax = plt.subplots(figsize=(8, 4))
fig_wf.patch.set_facecolor("#f8fafc"); ax.set_facecolor("#f8fafc")
colors_shap = ["#ef4444" if v > 0 else "#3b82f6" for v in sv_patient[top_idx]]
ax.barh([f"{feature_cols[i]}  =  {input_data.iloc[0,i]:.2f}" for i in top_idx],
        sv_patient[top_idx], color=colors_shap, edgecolor="white", height=0.6)
ax.axvline(0, color="#1e293b", linewidth=1)
ax.set_xlabel("SHAP value (impact on prediction)", color="#475569")
ax.set_title(f"Patient S.No {patient_sno} — SHAP  |  base value: {base_val:.3f}",
             color="#1e293b", fontweight="bold")
ax.tick_params(colors="#475569")
for spine in ax.spines.values(): spine.set_edgecolor("#e2e8f0")
ax.legend(handles=[mpatches.Patch(color="#ef4444", label="↑ Increases risk"),
                   mpatches.Patch(color="#3b82f6", label="↓ Decreases risk")],
          loc="lower right", framealpha=0.7)
plt.tight_layout(); st.pyplot(fig_wf); plt.close()

# ─────────────────────────────────────────────
# SHAP GLOBAL
# ─────────────────────────────────────────────
st.markdown("---")
st.header("📊 Global SHAP Feature Importance (XGBoost sub-model)")
fig_sum, ax_s = plt.subplots(figsize=(9, 4))
fig_sum.patch.set_facecolor("#f8fafc"); ax_s.set_facecolor("#f8fafc")
mean_abs_shap = np.abs(shap_vals).mean(axis=0)
sorted_fi     = np.argsort(mean_abs_shap)
ax_s.barh([shap_cols[i] for i in sorted_fi], mean_abs_shap[sorted_fi],
          color="#4f46e5", edgecolor="white", height=0.6)
ax_s.set_xlabel("Mean |SHAP value|", color="#475569")
ax_s.set_title("Global Feature Importance — SHAP (XGBoost)", color="#1e293b", fontweight="bold")
ax_s.tick_params(colors="#475569")
for spine in ax_s.spines.values(): spine.set_edgecolor("#e2e8f0")
plt.tight_layout(); st.pyplot(fig_sum); plt.close()

st.subheader("🐝 SHAP Beeswarm Plot (Feature Impact Distribution)")
shap.summary_plot(shap_vals, pd.DataFrame(X_shap, columns=shap_cols),
                  plot_type="dot", show=False, plot_size=None)
plt.tight_layout(); st.pyplot(plt.gcf()); plt.close("all")

# ─────────────────────────────────────────────
# MODEL INSIGHTS
# ─────────────────────────────────────────────
st.markdown("---")
st.header("🔎 Model Insights")
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("""<div class="card"><b>📌 Dominant Risk Factors</b><br><br>
    ✔ HbA1c Level<br>✔ Blood Glucose Level<br>✔ BMI<br>
    ✔ Age<br>✔ Smoking History</div>""", unsafe_allow_html=True)
with col2:
    st.markdown("""<div class="card"><b>🏗 Hybrid Architecture</b><br><br>
    • Random Forest — nonlinear interactions, robust to outliers<br>
    • XGBoost — gradient boosting, high accuracy on tabular data<br>
    • SVM — kernel-based, excellent binary classification<br>
    • Soft-Voting — averages probabilities from all 3 models</div>""", unsafe_allow_html=True)
with col3:
    st.markdown("""<div class="card"><b>🔍 SHAP Explainability</b><br><br>
    • SHAP = SHapley Additive exPlanations<br>
    • Per-feature contribution for each prediction<br>
    • Beeswarm plot shows global importance distribution</div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ACCURACY COMPARISON
# ─────────────────────────────────────────────
st.markdown("---")
st.subheader("📈 Model Accuracy Comparison")
mc1, mc2, mc3, mc4 = st.columns(4)
mc1.metric("🌳 Random Forest",  f"{rf_acc*100:.2f}%")
mc2.metric("⚡ XGBoost",         f"{xgb_acc*100:.2f}%")
mc3.metric("🔷 SVM",             f"{svm_acc*100:.2f}%")
mc4.metric("🤝 Hybrid Ensemble", f"{hyb_acc*100:.2f}%",
           delta=f"+{(hyb_acc - max(rf_acc, xgb_acc, svm_acc))*100:.2f}% vs best single")

fig_acc, ax_acc = plt.subplots(figsize=(6, 3))
fig_acc.patch.set_facecolor("#f8fafc"); ax_acc.set_facecolor("#f8fafc")
accs = [rf_acc*100, xgb_acc*100, svm_acc*100, hyb_acc*100]
bars = ax_acc.bar(["Random Forest","XGBoost","SVM","Hybrid"], accs,
                   color=["#3b82f6","#f59e0b","#a78bfa","#10b981"], edgecolor="white", width=0.5)
ax_acc.set_ylim(min(accs)-2, 100)
ax_acc.set_ylabel("Accuracy (%)", color="#475569")
ax_acc.set_title("Model Accuracy Comparison", color="#1e293b", fontweight="bold")
ax_acc.tick_params(colors="#475569")
for spine in ax_acc.spines.values(): spine.set_edgecolor("#e2e8f0")
for bar, acc in zip(bars, accs):
    ax_acc.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
                f"{acc:.2f}%", ha="center", va="bottom", fontsize=9, color="#1e293b")
plt.tight_layout(); st.pyplot(fig_acc); plt.close()

st.caption("⚠ This system provides predictive risk estimation and is not a medical diagnosis.")

# ─────────────────────────────────────────────
# MANUAL CALCULATION — HYBRID PREDICTION PROOF
# ─────────────────────────────────────────────
st.markdown("---")
st.header("🧮 Manual Calculation — Hybrid Prediction Proof")
st.markdown(f"""
> Step-by-step manual verification for **Patient S.No {patient_sno}** —
> confirming the Hybrid Soft-Voting prediction is mathematically correct.
""")

# Step 1 — Input Table
st.subheader("Step 1 — Patient Input Values")
st.dataframe(pd.DataFrame({
    "Feature":       ["Gender","Age","Hypertension","Heart Disease",
                      "Smoking History","BMI","HbA1c Level","Blood Glucose Level"],
    "Raw Value":     [gender, f"{age}", "Yes" if hypertension else "No",
                      "Yes" if heart_disease else "No", smoking_history,
                      f"{bmi:.2f}", f"{hba1c:.2f}", f"{glucose}"],
    "Encoded Value": [str(input_data.iloc[0,0]), str(input_data.iloc[0,1]),
                      str(input_data.iloc[0,2]), str(input_data.iloc[0,3]),
                      str(input_data.iloc[0,4]), f"{input_data.iloc[0,5]:.4f}",
                      f"{input_data.iloc[0,6]:.4f}", str(input_data.iloc[0,7])],
    "Scaled Value":  [f"{input_scaled[0,i]:.4f}" for i in range(8)]
}), use_container_width=True, hide_index=True)

# Step 2 — Individual Probabilities
st.subheader("Step 2 — Individual Model Probabilities")
rf_p0   = rf_fitted.predict_proba(input_scaled)[0][0]
rf_p1   = rf_fitted.predict_proba(input_scaled)[0][1]
xgb_p0  = xgb_fitted.predict_proba(input_scaled)[0][0]
xgb_p1  = xgb_fitted.predict_proba(input_scaled)[0][1]
svm_p0  = svm_fitted.predict_proba(input_scaled)[0][0]
svm_p1  = svm_fitted.predict_proba(input_scaled)[0][1]

st.dataframe(pd.DataFrame({
    "Model":                  ["Random Forest", "XGBoost", "SVM"],
    "P(No Diabetes) Class 0": [f"{rf_p0:.6f}",  f"{xgb_p0:.6f}", f"{svm_p0:.6f}"],
    "P(Diabetes) Class 1":    [f"{rf_p1:.6f}",  f"{xgb_p1:.6f}", f"{svm_p1:.6f}"],
    "Weight":                 ["1", "1", "1"]
}), use_container_width=True, hide_index=True)

# Step 3 — Soft-Voting Formula
st.subheader("Step 3 — Soft-Voting Formula (Manual Calculation)")

# Manual calculation uses 2 decimal places (standard human precision)
rf_p1_manual   = round(rf_p1,  2)
xgb_p1_manual  = round(xgb_p1, 2)
svm_p1_manual  = round(svm_p1, 2)
manual_p1      = (rf_p1_manual + xgb_p1_manual + svm_p1_manual) / 3
manual_p1_pct  = round(manual_p1 * 100, 2)
model_p1_exact = prob_hybrid / 100
diff_hyb_pct   = abs(manual_p1_pct - prob_hybrid)

manual_class_check = 1 if manual_p1 >= 0.5 else 0

st.markdown(f"""
<div class="card" style="font-family:monospace;font-size:15px;line-height:2.2;">
<b>Soft-Voting Formula (3 Models):</b><br>
Hybrid P(Diabetes) = (w1×RF + w2×XGB + w3×SVM) / (w1+w2+w3)<br><br>
<b>Step A — Individual model probabilities (2 decimal precision):</b><br>
&nbsp;&nbsp;RF &nbsp;= {rf_p1:.6f} → manual value = <b>{rf_p1_manual:.2f}</b><br>
&nbsp;&nbsp;XGB = {xgb_p1:.6f} → manual value = <b>{xgb_p1_manual:.2f}</b><br>
&nbsp;&nbsp;SVM = {svm_p1:.6f} → manual value = <b>{svm_p1_manual:.2f}</b><br><br>
<b>Step B — Apply Soft-Voting formula:</b><br>
&nbsp;&nbsp;= (1×{rf_p1_manual:.2f} + 1×{xgb_p1_manual:.2f} + 1×{svm_p1_manual:.2f}) / (1+1+1)<br>
&nbsp;&nbsp;= ({rf_p1_manual:.2f} + {xgb_p1_manual:.2f} + {svm_p1_manual:.2f}) / 3<br>
&nbsp;&nbsp;= {rf_p1_manual + xgb_p1_manual + svm_p1_manual:.2f} / 3<br>
&nbsp;&nbsp;= <b style="color:#2563eb;">{manual_p1:.4f} → {manual_p1_pct:.2f}%</b>
&nbsp; (Manual Calculation — 2 decimal precision)<br><br>
<b>Model Output (full precision):</b>
&nbsp;<b style="color:#10b981;">{model_p1_exact:.6f} → {prob_hybrid:.2f}%</b>
&nbsp; (Computer — 6 decimal precision)<br><br>
<b>Difference:</b> &nbsp;|{manual_p1_pct:.2f}% − {prob_hybrid:.2f}%| =
<b style="color:#f97316;">{diff_hyb_pct:.2f}%</b>
&nbsp; ← Precision gap between manual 2-decimal and computer 6-decimal calculation
</div>
""", unsafe_allow_html=True)

# Step 4 — Comparison Table
st.subheader("Step 4 — Manual vs Model Comparison Table")

rf_p1_man_pct  = round(rf_p1_manual  * 100, 2)
xgb_p1_man_pct = round(xgb_p1_manual * 100, 2)
svm_p1_man_pct = round(svm_p1_manual * 100, 2)

diff_rf  = abs(rf_p1_man_pct  - prob_rf)
diff_xgb = abs(xgb_p1_man_pct - prob_xgb)
diff_svm = abs(svm_p1_man_pct - prob_svm)

st.dataframe(pd.DataFrame({
    "Method":             ["Random Forest", "XGBoost", "SVM", "Hybrid Ensemble"],
    "Manual Calculation\n(2 Decimal Precision)": [
        f"{rf_p1_man_pct:.2f}%", f"{xgb_p1_man_pct:.2f}%",
        f"{svm_p1_man_pct:.2f}%", f"{manual_p1_pct:.2f}%"
    ],
    "Model Output\n(6 Decimal Precision)": [
        f"{prob_rf:.4f}%", f"{prob_xgb:.4f}%",
        f"{prob_svm:.4f}%", f"{prob_hybrid:.4f}%"
    ],
    "Difference":  [
        f"{diff_rf:.2f}%", f"{diff_xgb:.2f}%",
        f"{diff_svm:.2f}%", f"{diff_hyb_pct:.2f}%"
    ],
    "Reason": [
        "Precision gap", "Precision gap",
        "Precision gap", "Accumulated precision gap"
    ]
}), use_container_width=True, hide_index=True)

# Step 5 — Comparison Bar Graph
st.subheader("Step 5 — Manual vs Model Output Graph")
labels      = ["Random Forest", "XGBoost", "SVM", "Hybrid Ensemble"]
manual_vals = [rf_p1_man_pct, xgb_p1_man_pct, svm_p1_man_pct, manual_p1_pct]
model_vals  = [prob_rf, prob_xgb, prob_svm, prob_hybrid]
x     = np.arange(len(labels))
width = 0.35

fig_cmp, ax_cmp = plt.subplots(figsize=(12, 6))
fig_cmp.patch.set_facecolor("#f8fafc"); ax_cmp.set_facecolor("#f8fafc")
bars1 = ax_cmp.bar(x-width/2, manual_vals, width,
                    label="Manual Calculation (2dp)", color="#2563eb", edgecolor="white", alpha=0.9)
bars2 = ax_cmp.bar(x+width/2, model_vals, width,
                    label="Model Output (Full Precision)", color="#10b981", edgecolor="white", alpha=0.9)

# Dynamic y-axis
all_vals = manual_vals + model_vals
max_val  = max(all_vals) if max(all_vals) > 0 else 1
y_top    = max_val * 1.35
ax_cmp.set_ylim(0, y_top)
offset       = y_top * 0.015
match_offset = y_top * 0.08

for bar in bars1:
    h = bar.get_height()
    ax_cmp.text(bar.get_x()+bar.get_width()/2, h+offset,
                f"{h:.2f}%", ha="center", va="bottom",
                fontsize=9, color="#2563eb", fontweight="bold")
for bar in bars2:
    h = bar.get_height()
    ax_cmp.text(bar.get_x()+bar.get_width()/2, h+offset,
                f"{h:.2f}%", ha="center", va="bottom",
                fontsize=9, color="#10b981", fontweight="bold")

for i, (mv, mdv) in enumerate(zip(manual_vals, model_vals)):
    diff   = abs(mv - mdv)
    symbol = f"Δ {diff:.2f}%"
    color  = "#f97316"
    ax_cmp.annotate(symbol, xy=(x[i], max(mv, mdv)+match_offset),
                    ha="center", va="bottom", color=color,
                    fontsize=9, fontweight="bold")

ax_cmp.set_xticks(x)
ax_cmp.set_xticklabels(labels, color="#1e293b", fontsize=11)
ax_cmp.set_ylabel("Diabetes Probability (%)", color="#475569", fontsize=11)
ax_cmp.set_title(
    f"Patient S.No {patient_sno} — Manual Calculation vs Model Output",
    color="#1e293b", fontweight="bold", fontsize=13
)
ax_cmp.legend(fontsize=10, framealpha=0.8, loc="upper right")
ax_cmp.tick_params(colors="#475569")
for spine in ax_cmp.spines.values(): spine.set_edgecolor("#e2e8f0")
plt.tight_layout(); st.pyplot(fig_cmp); plt.close()

# Step 6 — Final Class Verification
st.subheader("Step 6 — Final Prediction Class Verification")
manual_class = 1 if manual_p1 >= 0.5 else 0
actual_match = model_class == actual_label
class_match  = manual_class == model_class

st.markdown(f"""
<div class="card" style="font-size:15px;line-height:2.4;">
<b>Decision Rule:</b> Predict Diabetes (1) if Hybrid P(Diabetes) ≥ 0.5<br>
<b>Manual Hybrid Probability (2dp precision):</b> {manual_p1:.4f}
{'≥' if manual_p1 >= 0.5 else '<'} 0.5
→ Manual Class = <b>{"1 — Diabetic" if manual_class==1 else "0 — Non-Diabetic"}</b><br>
<b>Model Predicted Class (full precision):</b> <b>{"1 — Diabetic" if model_class==1 else "0 — Non-Diabetic"}</b><br>
<b>Actual Label in Dataset:</b> <b>{"1 — Diabetic" if actual_label==1 else "0 — Non-Diabetic"}</b><br><br>
<span style="font-size:16px;font-weight:800;
color:{'#10b981' if class_match else '#ef4444'};">
{'✅ Manual class matches model class — Hybrid prediction is VERIFIED!'
 if class_match
 else '⚠ Class mismatch — check precision near the 0.5 threshold.'}
</span><br>
<span style="font-size:16px;font-weight:800;
color:{'#10b981' if actual_match else '#f97316'};">
{'✅ Model prediction matches actual dataset label!'
 if actual_match
 else '⚠ Model prediction differs from actual label (false positive/negative).'}
</span>
</div>
""", unsafe_allow_html=True)