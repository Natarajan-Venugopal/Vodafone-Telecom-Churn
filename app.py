
"""
Vodafone Telecom — Churn Dashboard (Streamlit)

"""

import warnings
warnings.filterwarnings("ignore")
from sklearn.exceptions import InconsistentVersionWarning
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO

st.set_page_config(layout="wide", page_title="Vodafone — Churn Dashboard")
sns.set_style("whitegrid")

BASE = Path(".")
MODEL_PATH = BASE / "models" / "best_churn_model.joblib"
SCALER_PATH = BASE / "models" / "scaler.joblib"
LE_GENDER_PATH = BASE / "models" / "le_gender.joblib"
LE_PARTNER_PATH = BASE / "models" / "le_partner.joblib"
GEO_KMEANS_PATH = BASE / "models" / "geo_kmeans.joblib"
ENRICHED_PATH = BASE / "outputs" / "telecom_churn_enriched.csv"
CLUSTERED_PATH = BASE / "outputs" / "telecom_churn_clustered.csv"
PLOTS_DIR = BASE / "plots"

FEATURE_COLS = [
    'age','num_dependents','estimated_salary','calls_made','sms_sent','data_used',
    'tenure_years','total_usage','calls_per_month','data_per_month','usage_intensity',
    'call_drop_proxy','recharge_freq_proxy','risk_cluster','gender_encoded','partner_encoded',
    'calls_per_day','sms_per_day','data_per_day',
    'low_call_volume_flag','high_sms_ratio','engagement_score','salary_to_usage_ratio',
    'is_vodafone','geo_cluster'
]

def show_image(fname, caption=None):
    p = PLOTS_DIR / fname
    if p.exists():
        st.image(str(p), caption=caption, use_container_width=True)
        return True
    st.info(f"Plot not found: {p.name}")
    return False

def to_xlsx_bytes(df):
    out = BytesIO()
    with pd.ExcelWriter(out, engine="xlsxwriter") as writer:
        df.to_excel(writer, index=False, sheet_name="Recommendations")
    return out.getvalue()

@st.cache_resource
def load_artifacts():
    m = sc = lg = lp = gk = None
    try:
        if MODEL_PATH.exists(): m = joblib.load(MODEL_PATH)
    except Exception: m = None
    try:
        if SCALER_PATH.exists(): sc = joblib.load(SCALER_PATH)
    except Exception: sc = None
    try:
        if LE_GENDER_PATH.exists(): lg = joblib.load(LE_GENDER_PATH)
        if LE_PARTNER_PATH.exists(): lp = joblib.load(LE_PARTNER_PATH)
    except Exception: lg = lp = None
    try:
        if GEO_KMEANS_PATH.exists(): gk = joblib.load(GEO_KMEANS_PATH)
    except Exception: gk = None
    return m, sc, lg, lp, gk

model, scaler, le_gender, le_partner, geo_kmeans = load_artifacts()

df_enriched = None
df_clustered = None
if ENRICHED_PATH.exists():
    try: df_enriched = pd.read_csv(ENRICHED_PATH)
    except Exception: df_enriched = None
elif (BASE / "telecom_churn.csv").exists():
    try: df_enriched = pd.read_csv(BASE / "telecom_churn.csv")
    except Exception: df_enriched = None

if CLUSTERED_PATH.exists():
    try: df_clustered = pd.read_csv(CLUSTERED_PATH)
    except Exception: df_clustered = None

@st.cache_resource
def get_shap_explainer():
    try:
        import shap
    except Exception:
        return None
    if model is None: return None
    try:
        return shap.Explainer(model)
    except Exception:
        try: return shap.TreeExplainer(model)
        except Exception: return None

@st.cache_data(show_spinner=True)
def compute_shap_arrays(X_sample_df):
    import numpy as _np
    expl = get_shap_explainer()
    if expl is None: return None
    try:
        shap_expl = expl(X_sample_df)
        if hasattr(shap_expl, "values"):
            shap_vals = _np.array(shap_expl.values)
        else:
            shap_vals = _np.array(shap_expl)
        if hasattr(shap_expl, "base_values"):
            base_vals = _np.array(shap_expl.base_values)
        elif hasattr(expl, "expected_value"):
            base_vals = _np.array(expl.expected_value)
        else:
            base_vals = _np.zeros(shap_vals.shape[0])
        return {"shap_values": shap_vals, "base_values": base_vals, "feature_names": list(X_sample_df.columns)}
    except Exception:
        return None

def encode_row(inp, le_gender, le_partner, geo_kmeans):
    row = dict(inp)
    try:
        if 'date_of_registration' in row and pd.notnull(row['date_of_registration']):
            reg = pd.to_datetime(row['date_of_registration'])
            ref = pd.Timestamp('2023-12-31')
            tenure_days = (ref - reg).days
            row['tenure_days'] = tenure_days
            row['tenure_years'] = tenure_days / 365.25
        else:
            row['tenure_days'] = row.get('tenure_days', 365)
            row['tenure_years'] = row.get('tenure_years', 1.0)
    except Exception:
        row['tenure_days'] = row.get('tenure_days', 365)
        row['tenure_years'] = row.get('tenure_years', 1.0)

    row['calls_made'] = float(row.get('calls_made', 0))
    row['sms_sent'] = float(row.get('sms_sent', 0))
    row['data_used'] = float(row.get('data_used', 0))
    row['total_usage'] = row['calls_made'] + row['sms_sent'] + row['data_used']
    row['calls_per_month'] = row['calls_made'] / (row['tenure_years'] * 12 + 1)
    row['data_per_month'] = row['data_used'] / (row['tenure_years'] * 12 + 1)
    row['usage_intensity'] = row['total_usage'] / (row['tenure_days'] + 1)
    row['call_drop_proxy'] = int(row.get('calls_made', 0) < 10)
    row['recharge_freq_proxy'] = row.get('sms_sent', 0) / (row['tenure_days'] + 1)
    row['calls_per_day'] = row['calls_made'] / (row['tenure_days'] + 1)
    row['sms_per_day'] = row['sms_sent'] / (row['tenure_days'] + 1)
    row['data_per_day'] = row['data_used'] / (row['tenure_days'] + 1)
    row['low_call_volume_flag'] = int(row['calls_per_day'] < 1)
    row['high_sms_ratio'] = int(row['sms_per_day'] > row['calls_per_day'])
    row['engagement_score'] = row['calls_per_day'] * 0.4 + row['sms_per_day'] * 0.3 + row['data_per_day'] * 0.3
    row['salary_to_usage_ratio'] = row.get('estimated_salary', 0) / (row['total_usage'] + 1)
    row['is_vodafone'] = int(row.get('telecom_partner', '') == 'Vodafone')

    try: row['gender_encoded'] = int(le_gender.transform([row.get('gender', 'M')])[0]) if le_gender is not None else 0
    except Exception: row['gender_encoded'] = 0
    try: row['partner_encoded'] = int(le_partner.transform([row.get('telecom_partner', 'Other')])[0]) if le_partner is not None else 0
    except Exception: row['partner_encoded'] = 0

    if geo_kmeans is not None and all(k in row for k in ['state','city','pincode']):
        try:
            vals = np.array([hash(str(row['state'])) % 1000, hash(str(row['city'])) % 1000, int(row['pincode']) % 1000]).reshape(1,-1)
            row['geo_cluster'] = int(geo_kmeans.predict(vals)[0])
        except Exception:
            row['geo_cluster'] = 0
    else:
        row['geo_cluster'] = 0

    row['risk_cluster'] = int(row.get('risk_cluster', 0))
    final = {c: float(row.get(c, 0)) for c in FEATURE_COLS}
    return pd.DataFrame([final])

def run_model_predict(df_features):
    X = df_features[FEATURE_COLS].astype(float)
    if scaler is not None:
        try: X_scaled = scaler.transform(X)
        except Exception: X_scaled = X.values
    else:
        X_scaled = X.values
    if model is None:
        st.warning("Model not loaded")
        return None
    try:
        return model.predict_proba(X_scaled)[:,1]
    except Exception:
        try: return model.predict(X_scaled)
        except Exception: return np.zeros(len(X_scaled))

def rec_churn_dist(df):
    if df is None or 'churn' not in df.columns: return ["Dataset or churn missing"]
    r = df['churn'].mean()
    out = [f"Baseline churn: {r:.2%}"]
    if r >= 0.15:
        out += ["High churn — pilot retention for top customers", "A/B test discount vs bundle"]
    elif r >= 0.08:
        out += ["Mid churn — targeted promos & monitor 4–8 weeks", "Segment by spend & tenure"]
    else:
        out += ["Low churn — focus retention budget on high-LTV segments"]
    return out

def rec_partner(df):
    if df is None or 'telecom_partner' not in df.columns: return ["Partner data missing"]
    pc = df.groupby('telecom_partner')['churn'].mean().sort_values(ascending=False)
    top = pc.index[0]; top_r = pc.iloc[0]
    return [f"Highest churn: {top} ({top_r:.2%})", "Technical/SLA audit", "Targeted retention campaigns"]

def rec_age(df):
    if df is None or 'age' not in df.columns: return ["Age data missing"]
    m1 = df[df['churn']==1]['age'].median()
    m0 = df[df['churn']==0]['age'].median()
    out = [f"Median age churned: {m1:.0f} | not churned: {m0:.0f}"]
    if m1 < m0-2: out.append("Younger churn more — youth bundles")
    elif m1 > m0+2: out.append("Older churn more — simplify plans")
    else: out.append("No major age skew")
    return out

def rec_data(df):
    if df is None or 'data_used' not in df.columns: return ["Data usage missing"]
    m1 = df[df['churn']==1]['data_used'].median()
    m0 = df[df['churn']==0]['data_used'].median()
    out = [f"Median data — churned: {m1:.0f} MB | not churned: {m0:.0f} MB"]
    if m1 < m0: out.append("Churners use less data — re-engagement offers")
    elif m1 > m0: out.append("Churners use more — price-sensitive; offer loyalty data")
    else: out.append("Investigate price/billing/network")
    return out

def rec_clusters(df_clustered, df):
    if df_clustered is None: return ["Clustered data missing"]
    try:
        ca = df_clustered.groupby('risk_cluster')['churn'].agg(['mean','count']).reset_index()
        ca['churn_rate'] = ca['mean']*100
        highest = ca.sort_values('churn_rate', ascending=False).iloc[0]
        out = [f"Highest-risk cluster {int(highest['risk_cluster'])}: {highest['churn_rate']:.1f}% ({int(highest['count'])})",
               "Prioritize retention & NOC checks", "Allocate budget by geo & LTV"]
        if 'call_drop_proxy' in df_clustered.columns:
            means = df_clustered.groupby('risk_cluster')['call_drop_proxy'].mean()
            probs = means[means>0.2]
            if not probs.empty: out.append(f"Clusters {list(probs.index)} show high call-drop proxy")
        return out
    except Exception:
        return ["Could not compute cluster recommendations"]

st.title("Vodafone — Churn Dashboard")
st.write("Predict, explain, and generate business recommendations for at-risk customers.")

c1,c2,c3,c4 = st.columns(4)
with c1:
    st.metric("Customers", f"{len(df_enriched):,}" if df_enriched is not None else "Dataset missing")
with c2:
    st.metric("Baseline churn", f"{df_enriched['churn'].mean():.2%}" if df_enriched is not None and 'churn' in df_enriched.columns else "N/A")
with c3:
    st.metric("Model", "Loaded" if model is not None else "Missing")
with c4:
    st.metric("Scaler", "Loaded" if scaler is not None else "Missing")

st.markdown("---")
left,right = st.columns([2,1])

with left:
    st.subheader("Visualizations & Recommendations")
    st.markdown("### Churn Distribution")
    show_image("1_churn_distribution.png","Churn Distribution")
    for r in rec_churn_dist(df_enriched): st.write("- "+r)

    st.markdown("### Churn by Telecom Partner")
    show_image("2_churn_by_partner.png","Churn by partner")
    for r in rec_partner(df_enriched): st.write("- "+r)

    st.markdown("### Age Distribution")
    show_image("3_age_distribution_churn.png","Age by churn")
    for r in rec_age(df_enriched): st.write("- "+r)

    st.markdown("### Data Usage by Churn")
    show_image("data_usage_vs_churn.png","Data usage vs churn")
    for r in rec_data(df_enriched): st.write("- "+r)

    st.markdown("### Risk Clusters")
    if df_clustered is not None:
        st.dataframe(df_clustered[['customer_id','risk_cluster','churn']].head(200))
        show_image("7_risk_clusters.png","Risk clusters")
        for r in rec_clusters(df_clustered, df_enriched): st.write("- "+r)
        show_image("8_call_drop_by_cluster.png","Call-drop proxy by cluster")
    else:
        st.info("Clustered output not found")

    st.markdown("---")
    st.subheader("SHAP Driver Analysis (sampled & cached)")
    if model is None or df_enriched is None:
        st.info("Model or data missing for SHAP")
    else:
        sample_n = min(800, max(200, int(len(df_enriched)*0.01)))
        if all(c in df_enriched.columns for c in FEATURE_COLS):
            X_shap = df_enriched[FEATURE_COLS].sample(sample_n, random_state=42).reset_index(drop=True)
        else:
            sample_rows = df_enriched.sample(sample_n, random_state=42)
            prepared = [encode_row(r.to_dict(), le_gender, le_partner, geo_kmeans) for _,r in sample_rows.iterrows()]
            X_shap = pd.concat(prepared, ignore_index=True)
        st.text(f"Computing SHAP on {len(X_shap)} rows (cached)")
        shap_dict = compute_shap_arrays(X_shap)
        if shap_dict is not None:
            try:
                import shap
                shap_vals = shap_dict["shap_values"]
                plt.figure(figsize=(9,4))
                shap.summary_plot(shap_vals, X_shap, show=False)
                st.pyplot(plt.gcf()); plt.clf()
                st.write("Global drivers shown above. Use drivers to prioritize network/price/engagement fixes.")
            except Exception:
                fi = getattr(model, "feature_importances_", None)
                if fi is not None:
                    imp_df = pd.DataFrame({"feature":FEATURE_COLS,"importance":fi}).sort_values("importance",ascending=False)
                    st.bar_chart(imp_df.set_index("feature").head(10))
                else:
                    st.info("No SHAP or importances available")
        else:
            fi = getattr(model, "feature_importances_", None)
            if fi is not None:
                imp_df = pd.DataFrame({"feature":FEATURE_COLS,"importance":fi}).sort_values("importance",ascending=False)
                st.bar_chart(imp_df.set_index("feature").head(10))
            else:
                st.info("SHAP unavailable")

with right:
    st.subheader("Single Customer Prediction")
    with st.form("single"):
        cid = st.text_input("Customer ID","new_1")
        telecom_partner = st.selectbox("Telecom Partner",["Vodafone","Airtel","Reliance Jio","BSNL","Other"])
        gender = st.selectbox("Gender",["M","F","Other"])
        age = st.number_input("Age",10,120,35)
        state = st.text_input("State","Karnataka")
        city = st.text_input("City","Bangalore")
        pincode = st.text_input("Pincode","560001")
        date_of_registration = st.date_input("Date of registration")
        num_dependents = st.number_input("Dependents",0,20,1)
        estimated_salary = st.number_input("Estimated salary",0,1_000_000,50000)
        calls_made = st.number_input("Calls made",0,100000,50)
        sms_sent = st.number_input("SMS sent",0,100000,30)
        data_used = st.number_input("Data used (MB)",0,10_000_000,3000)
        submit = st.form_submit_button("Predict")

    if submit:
        inp = {'customer_id':cid,'telecom_partner':telecom_partner,'gender':gender,'age':age,'state':state,'city':city,'pincode':pincode,
               'date_of_registration':str(date_of_registration),'num_dependents':num_dependents,'estimated_salary':estimated_salary,
               'calls_made':calls_made,'sms_sent':sms_sent,'data_used':data_used}
        df_feat = encode_row(inp, le_gender, le_partner, geo_kmeans)
        proba = run_model_predict(df_feat)
        if proba is not None:
            score = float(proba[0])
            st.metric("Churn probability", f"{score:.2%}")
            risk = "High" if score>=0.7 else ("Medium" if score>=0.4 else "Low")
            st.write(f"Risk: **{risk}**")
            recs = []
            if score>=0.7:
                recs += ["Immediate retention: 20% 3-month discount","Assign priority support"]
            elif score>=0.4:
                recs += ["Nudge: promo + monitor 2 weeks"]
            else:
                recs += ["Loyalty: small reward + referral invite"]
            if df_feat['call_drop_proxy'].iloc[0]==1: recs.append("Network check: open NOC ticket")
            if df_feat['salary_to_usage_ratio'].iloc[0]>10000: recs.append("Price sensitivity: propose tailored bundle")
            st.markdown("**Recommendations**")
            for r in recs: st.write("- "+r)
            out_df = pd.DataFrame({"customer_id":[cid],"churn_probability":[score],"risk_bucket":[risk],"recommendations":[" | ".join(recs)]})
            st.download_button("Download rec (xlsx)", data=to_xlsx_bytes(out_df), file_name=f"rec_{cid}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

            st.markdown("#### SHAP explanation")
            expl = get_shap_explainer()
            if expl is None:
                st.info("SHAP explainer unavailable")
            else:
                if st.button("Show SHAP waterfall for this customer"):
                    try:
                        import shap
                        sv = expl(df_feat)
                        try:
                            plt.figure(figsize=(6,4))
                            shap.plots.waterfall(sv[0], show=False)
                            st.pyplot(plt.gcf()); plt.clf()
                        except Exception:
                            plt.figure(figsize=(6,4))
                            shap.plots._waterfall.waterfall_legacy(sv[0], show=False)
                            st.pyplot(plt.gcf()); plt.clf()
                    except Exception as e:
                        st.write("SHAP single-customer failed:", e)

    st.markdown("---")
    st.subheader("Batch Scoring")
    uploaded = st.file_uploader("Upload CSV for batch scoring", type=["csv"])
    if uploaded is not None:
        batch = pd.read_csv(uploaded)
        st.write(f"Preparing {len(batch)} rows")
        prepared = [encode_row(r.to_dict(), le_gender, le_partner, geo_kmeans) for _,r in batch.iterrows()]
        X_batch = pd.concat(prepared, ignore_index=True)
        probs = run_model_predict(X_batch)
        if probs is not None:
            batch['churn_probability'] = probs
            batch['risk_bucket'] = pd.cut(batch['churn_probability'], bins=[-0.01,0.4,0.7,1.0], labels=["Low","Medium","High"])
            def br(x):
                s = x['churn_probability']
                if s>=0.7: return "Immediate retention: discount + VIP support"
                elif s>=0.4: return "Nudge: promo + monitor"
                else: return "Maintain: reward loyalty"
            batch['recommendation'] = batch.apply(br, axis=1)
            st.dataframe(batch.head(200))
            st.download_button("Download scored batch", data=batch.to_csv(index=False).encode('utf-8'), file_name="batch_churn_scores.csv", mime="text/csv")

st.markdown("---")
st.subheader("Recommendation Templates")
st.markdown("""
**High (≥70%)** – Immediate personalized retention: discount, VIP support, call outreach.  
**Medium (40–70%)** – Targeted nudges: promos, monitor for 2–4 weeks.  
**Low (<40%)** – Loyalty & referral programs.  
Operational: prioritize NOC for high call_drop_proxy clusters; allocate retention budget by geo & LTV; use SHAP drivers to pick network vs price vs engagement fixes.
""")
