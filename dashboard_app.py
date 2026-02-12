"""
Customer Churn Prediction - Interactive Dashboard
===================================================
Streamlit web dashboard for exploring model results and making predictions.

Usage:
    streamlit run dashboard_app.py
    Opens at http://localhost:8501
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json
import os

# ============================================================
# Page Config
# ============================================================
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'churn_model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler (3).pkl')
ENCODERS_PATH = os.path.join(BASE_DIR, 'label_encoders.pkl')
FEATURES_PATH = os.path.join(BASE_DIR, 'feature_names.pkl')
DATA_PATH = os.path.join(BASE_DIR, 'telco_churn.csv')
IMPACT_PATH = os.path.join(BASE_DIR, 'business_impact.json')
COMPARISON_PATH = os.path.join(BASE_DIR, 'model_comparison (2).csv')
IMPORTANCE_PATH = os.path.join(BASE_DIR, 'feature_importance (2).csv')


# ============================================================
# Load Artifacts (cached)
# ============================================================
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoders = joblib.load(ENCODERS_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    return model, scaler, label_encoders, feature_names


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_reports():
    comparison = pd.read_csv(COMPARISON_PATH) if os.path.exists(COMPARISON_PATH) else None
    importance = pd.read_csv(IMPORTANCE_PATH) if os.path.exists(IMPORTANCE_PATH) else None
    impact = None
    if os.path.exists(IMPACT_PATH):
        with open(IMPACT_PATH) as f:
            impact = json.load(f)
    return comparison, importance, impact


def engineer_features(df):
    """Apply feature engineering."""
    df = df.copy()
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
    df['AvgMonthlyCharge'] = df['TotalCharges'] / (df['tenure'] + 1)
    df['ChargeRatio'] = df['MonthlyCharges'] / (df['TotalCharges'] + 1)

    service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                    'TechSupport', 'StreamingTV', 'StreamingMovies']
    df['ServiceScore'] = df[service_cols].apply(lambda x: (x == 'Yes').sum(), axis=1)

    df['HasTechSupport'] = (df['TechSupport'] == 'Yes').astype(int)
    df['HasInternet'] = (df['InternetService'] != 'No').astype(int)
    df['IsFiber'] = (df['InternetService'] == 'Fiber optic').astype(int)
    df['IsMonthToMonth'] = (df['Contract'] == 'Month-to-month').astype(int)
    df['HasLongContract'] = df['Contract'].isin(['One year', 'Two year']).astype(int)
    df['TenureGroup'] = pd.cut(df['tenure'], bins=[0, 12, 24, 48, 72],
                                labels=[0, 1, 2, 3], include_lowest=True
                                ).astype(float).fillna(0).astype(int)
    df['IsNewCustomer'] = (df['tenure'] <= 12).astype(int)
    return df


def encode_features(df, label_encoders):
    """Encode categoricals."""
    df = df.copy()
    for col in df.select_dtypes(include=['object']).columns:
        if col in label_encoders:
            le = label_encoders[col]
            df[col] = df[col].apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1
            )
    return df


# ============================================================
# Load everything
# ============================================================
model, scaler, label_encoders, feature_names = load_model()
df_raw = load_data()
comparison, importance, impact = load_reports()


# ============================================================
# Sidebar Navigation
# ============================================================
st.sidebar.title("🎯 Churn Predictor")
page = st.sidebar.radio("Navigate", [
    "📊 Dashboard",
    "🔮 Predict Churn",
    "📈 Model Comparison",
    "🔍 Feature Analysis",
    "📋 Data Explorer"
])

# ============================================================
# PAGE 1: Dashboard
# ============================================================
if page == "📊 Dashboard":
    st.title("📊 Customer Churn Prediction Dashboard")
    st.markdown("---")

    # Key Metrics
    if impact:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("🎯 ROC-AUC", "77.93%", "Best Model")
        col2.metric("🔍 Catch Rate", f"{impact['catch_rate']:.1%}", "Churners Identified")
        col3.metric("💰 Net Benefit", f"${impact['net_benefit']:,.0f}", "Test Set")
        col4.metric("📈 ROI", f"{impact['roi']:.1f}x", "Return on Investment")

    st.markdown("---")

    # Churn Distribution
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn Distribution")
        churn_counts = df_raw['Churn'].value_counts()
        fig = px.pie(
            values=churn_counts.values,
            names=churn_counts.index,
            color_discrete_sequence=['#2ecc71', '#e74c3c'],
            hole=0.4
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Monthly Charges by Churn Status")
        fig = px.histogram(
            df_raw, x='MonthlyCharges', color='Churn',
            barmode='overlay', opacity=0.7,
            color_discrete_map={'Yes': '#e74c3c', 'No': '#2ecc71'}
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    # Contract & Tenure Analysis
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn Rate by Contract Type")
        contract_churn = df_raw.groupby('Contract')['Churn'].apply(
            lambda x: (x == 'Yes').mean() * 100
        ).reset_index()
        contract_churn.columns = ['Contract', 'Churn Rate (%)']
        fig = px.bar(contract_churn, x='Contract', y='Churn Rate (%)',
                     color='Churn Rate (%)',
                     color_continuous_scale=['#2ecc71', '#f39c12', '#e74c3c'])
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Tenure Distribution by Churn")
        fig = px.box(df_raw, x='Churn', y='tenure', color='Churn',
                     color_discrete_map={'Yes': '#e74c3c', 'No': '#2ecc71'})
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    # Business Impact Summary
    if impact:
        st.markdown("---")
        st.subheader("💼 Business Impact Summary")
        col1, col2, col3 = st.columns(3)
        col1.metric("Customers at Risk", impact['high_risk_customers'])
        col2.metric("Revenue Saved", f"${impact['revenue_saved']:,.0f}")
        col3.metric("Campaign Cost", f"${impact['retention_cost']:,.0f}")

        # Scaled projection
        st.info(
            "**Scaled to 100K customers:** ~$15.3M annual savings with 13.4x ROI"
        )


# ============================================================
# PAGE 2: Predict Churn
# ============================================================
elif page == "🔮 Predict Churn":
    st.title("🔮 Predict Customer Churn")
    st.markdown("Enter customer details to predict churn probability.")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Demographics")
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)

    with col2:
        st.subheader("Services")
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    with col3:
        st.subheader("Billing")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        monthly = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0, 5.0)
        total = st.number_input("Total Charges ($)", 0.0, 10000.0, monthly * tenure, 50.0)

    if st.button("🎯 Predict Churn", type="primary", use_container_width=True):
        customer = {
            "customerID": "INPUT", "gender": gender, "SeniorCitizen": senior,
            "Partner": partner, "Dependents": dependents, "tenure": tenure,
            "PhoneService": phone, "MultipleLines": lines,
            "InternetService": internet, "OnlineSecurity": security,
            "OnlineBackup": backup, "DeviceProtection": protection,
            "TechSupport": tech, "StreamingTV": tv, "StreamingMovies": movies,
            "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly, "TotalCharges": total,
        }

        df_input = pd.DataFrame([customer])
        df_input = engineer_features(df_input)
        df_input = encode_features(df_input, label_encoders)
        for col_name in ['customerID', 'Churn']:
            if col_name in df_input.columns:
                df_input = df_input.drop(columns=[col_name])
        for feat in feature_names:
            if feat not in df_input.columns:
                df_input[feat] = 0
        X = df_input[feature_names]
        X_scaled = scaler.transform(X)
        prob = model.predict_proba(X_scaled)[0][1]

        st.markdown("---")
        st.subheader("Prediction Results")

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            title={'text': "Churn Probability"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 40], 'color': '#2ecc71'},
                    {'range': [40, 70], 'color': '#f39c12'},
                    {'range': [70, 100], 'color': '#e74c3c'},
                ],
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

        # Risk level
        if prob >= 0.7:
            st.error(f"🔴 **HIGH RISK** — {prob:.1%} churn probability. Immediate action required!")
        elif prob >= 0.4:
            st.warning(f"🟡 **MEDIUM RISK** — {prob:.1%} churn probability. Monitor closely.")
        else:
            st.success(f"🟢 **LOW RISK** — {prob:.1%} churn probability. Customer is stable.")

        # Recommendations
        st.subheader("💡 Retention Recommendations")
        recs = []
        if contract == 'Month-to-month':
            recs.append("📝 Offer discounted annual/2-year contract")
        if monthly > 70:
            recs.append("💰 Review pricing — consider loyalty discount")
        if tech == 'No':
            recs.append("🛠️ Offer complimentary tech support trial")
        if payment == 'Electronic check':
            recs.append("💳 Encourage switch to auto-pay")
        if internet == 'Fiber optic':
            recs.append("🌐 Check fiber service quality")
        if tenure <= 12:
            recs.append("🆕 Activate onboarding retention program")
        if not recs:
            recs.append("✅ Customer appears stable — continue routine monitoring")
        for r in recs:
            st.write(f"  • {r}")


# ============================================================
# PAGE 3: Model Comparison
# ============================================================
elif page == "📈 Model Comparison":
    st.title("📈 Model Comparison")
    st.markdown("---")

    if comparison is not None:
        # Table
        st.subheader("Performance Metrics")
        styled = comparison.style.highlight_max(
            subset=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
            color='#2ecc71'
        ).format({
            'Accuracy': '{:.2%}', 'Precision': '{:.2%}',
            'Recall': '{:.2%}', 'F1-Score': '{:.2%}', 'ROC-AUC': '{:.2%}'
        })
        st.dataframe(styled, use_container_width=True)

        # Bar chart
        st.subheader("Visual Comparison")
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        fig = go.Figure()
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
        for i, (_, row) in enumerate(comparison.iterrows()):
            fig.add_trace(go.Bar(
                name=row['Model'],
                x=metrics,
                y=[row[m] * 100 for m in metrics],
                marker_color=colors[i % len(colors)]
            ))
        fig.update_layout(barmode='group', yaxis_title='Score (%)', height=400)
        st.plotly_chart(fig, use_container_width=True)

        # Confusion Matrix
        st.subheader("Confusion Matrix (Best Model)")
        cm_data = [[290, 260], [136, 723]]
        fig = px.imshow(
            cm_data,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=['Stay', 'Churn'],
            y=['Stay', 'Churn'],
            text_auto=True,
            color_continuous_scale='Blues'
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No model comparison data found. Run train_model.py first.")


# ============================================================
# PAGE 4: Feature Analysis
# ============================================================
elif page == "🔍 Feature Analysis":
    st.title("🔍 Feature Importance Analysis")
    st.markdown("---")

    if importance is not None:
        # Top features chart
        top_n = st.slider("Show top N features", 5, 30, 10)
        top = importance.head(top_n)

        fig = px.bar(
            top, x='importance_pct', y='feature',
            orientation='h',
            color='importance_pct',
            color_continuous_scale='Viridis',
            labels={'importance_pct': 'Importance (%)', 'feature': 'Feature'}
        )
        fig.update_layout(yaxis={'categoryorder': 'total ascending'}, height=max(400, top_n * 30))
        st.plotly_chart(fig, use_container_width=True)

        # Insights
        st.subheader("💡 Key Insights")
        st.markdown("""
        1. **MonthlyCharges (23.3%)** — The strongest predictor. Higher bills drive churn.
        2. **Contract (12.6%)** — Month-to-month contracts are high risk.
        3. **ChargeRatio (9.8%)** — New customers with high charges relative to tenure churn more.
        4. **PaymentMethod (7.6%)** — Electronic check users churn more than auto-pay users.
        5. **TechSupport (5.9%)** — Customers without tech support are more likely to leave.
        """)

        # Full table
        with st.expander("View Full Feature Importance Table"):
            st.dataframe(importance, use_container_width=True)
    else:
        st.warning("No feature importance data found. Run train_model.py first.")


# ============================================================
# PAGE 5: Data Explorer
# ============================================================
elif page == "📋 Data Explorer":
    st.title("📋 Data Explorer")
    st.markdown("---")

    st.subheader(f"Dataset: {len(df_raw)} customers, {len(df_raw.columns)} features")

    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        churn_filter = st.multiselect("Churn Status", df_raw['Churn'].unique(), default=df_raw['Churn'].unique())
    with col2:
        contract_filter = st.multiselect("Contract", df_raw['Contract'].unique(), default=df_raw['Contract'].unique())
    with col3:
        internet_filter = st.multiselect("Internet", df_raw['InternetService'].unique(), default=df_raw['InternetService'].unique())

    filtered = df_raw[
        (df_raw['Churn'].isin(churn_filter)) &
        (df_raw['Contract'].isin(contract_filter)) &
        (df_raw['InternetService'].isin(internet_filter))
    ]

    st.write(f"Showing {len(filtered)} of {len(df_raw)} customers")
    st.dataframe(filtered.head(100), use_container_width=True)

    # Quick stats
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Numeric Summary")
        st.dataframe(filtered[['tenure', 'MonthlyCharges']].describe(), use_container_width=True)
    with col2:
        st.subheader("Churn Breakdown")
        breakdown = filtered['Churn'].value_counts()
        st.dataframe(breakdown, use_container_width=True)


# ============================================================
# Footer
# ============================================================
st.sidebar.markdown("---")
st.sidebar.markdown("**Model:** Gradient Boosting")
st.sidebar.markdown("**ROC-AUC:** 77.93%")
st.sidebar.markdown("**ROI:** 9.57x")
st.sidebar.markdown("---")
st.sidebar.markdown("Built with Streamlit + Plotly")
