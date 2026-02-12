"""
Customer Churn Prediction - Demo Predictions Script
=====================================================
Loads the trained model and makes predictions on sample customer profiles.
Shows model performance summary and actionable retention recommendations.

Usage:
    python demo_predictions.py
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import joblib
import pandas as pd
import numpy as np
import json
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# Configuration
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


def print_header(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def print_subheader(title):
    print(f"\n  --- {title} ---")


def load_artifacts():
    """Load trained model and preprocessing artifacts."""
    print_header("CUSTOMER CHURN PREDICTION SYSTEM")
    print(f"\n  Loading model artifacts...")

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoders = joblib.load(ENCODERS_PATH)
    feature_names = joblib.load(FEATURES_PATH)

    print(f"  [OK] Model loaded: Gradient Boosting Classifier")
    print(f"  [OK] Scaler loaded: StandardScaler")
    print(f"  [OK] Label Encoders: {len(label_encoders)} categorical encoders")
    print(f"  [OK] Features: {len(feature_names)} total features")
    return model, scaler, label_encoders, feature_names


def engineer_features(df):
    """Apply the same feature engineering as training."""
    df = df.copy()

    # Convert TotalCharges to numeric
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)

    # Monetary features
    df['AvgMonthlyCharge'] = df['TotalCharges'] / (df['tenure'] + 1)
    df['ChargeRatio'] = df['MonthlyCharges'] / (df['TotalCharges'] + 1)

    # Service features
    service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                    'TechSupport', 'StreamingTV', 'StreamingMovies']
    df['ServiceScore'] = df[service_cols].apply(
        lambda x: (x == 'Yes').sum(), axis=1
    )

    # Binary indicators
    df['HasTechSupport'] = (df['TechSupport'] == 'Yes').astype(int)
    df['HasInternet'] = (df['InternetService'] != 'No').astype(int)
    df['IsFiber'] = (df['InternetService'] == 'Fiber optic').astype(int)
    df['IsMonthToMonth'] = (df['Contract'] == 'Month-to-month').astype(int)
    df['HasLongContract'] = df['Contract'].isin(['One year', 'Two year']).astype(int)

    # Tenure grouping
    df['TenureGroup'] = pd.cut(
        df['tenure'],
        bins=[0, 12, 24, 48, 72],
        labels=[0, 1, 2, 3],
        include_lowest=True
    ).astype(float).fillna(0).astype(int)

    df['IsNewCustomer'] = (df['tenure'] <= 12).astype(int)

    return df


def encode_features(df, label_encoders):
    """Encode categorical features using saved label encoders."""
    df = df.copy()
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if col in label_encoders:
            le = label_encoders[col]
            df[col] = df[col].apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1
            )
    return df


def predict_single(customer_data, model, scaler, label_encoders, feature_names):
    """Predict churn probability for a single customer."""
    df = pd.DataFrame([customer_data])
    df = engineer_features(df)
    df = encode_features(df, label_encoders)

    # Drop non-feature columns
    for col in ['customerID', 'Churn']:
        if col in df.columns:
            df = df.drop(columns=[col])

    # Ensure all features exist
    for feat in feature_names:
        if feat not in df.columns:
            df[feat] = 0

    X = df[feature_names]
    X_scaled = scaler.transform(X)

    churn_prob = model.predict_proba(X_scaled)[0][1]
    prediction = model.predict(X_scaled)[0]
    return churn_prob, prediction


def get_risk_level(prob):
    """Classify risk level."""
    if prob >= 0.7:
        return "HIGH RISK", "!!!"
    elif prob >= 0.4:
        return "MEDIUM RISK", "!!"
    else:
        return "LOW RISK", "."


def get_recommendations(customer, prob):
    """Generate retention recommendations."""
    recs = []
    if customer.get('Contract') == 'Month-to-month':
        recs.append("Offer discounted annual/2-year contract")
    if customer.get('MonthlyCharges', 0) > 70:
        recs.append("Review pricing - consider loyalty discount")
    if customer.get('TechSupport') == 'No':
        recs.append("Offer complimentary tech support trial")
    if customer.get('PaymentMethod') == 'Electronic check':
        recs.append("Encourage switch to auto-pay for convenience")
    if customer.get('InternetService') == 'Fiber optic':
        recs.append("Check fiber service quality - higher churn segment")
    if customer.get('tenure', 99) <= 12:
        recs.append("New customer - activate onboarding retention program")
    if prob >= 0.7:
        recs.append("*** IMMEDIATE ACTION: Assign dedicated account manager ***")
    return recs if recs else ["Customer appears stable - continue monitoring"]


def show_model_summary():
    """Display saved model performance summary."""
    print_header("MODEL PERFORMANCE SUMMARY")

    # Load comparison
    if os.path.exists(COMPARISON_PATH):
        comp = pd.read_csv(COMPARISON_PATH)
        print(f"\n  {'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'ROC-AUC':>10}")
        print(f"  {'-'*65}")
        for _, row in comp.iterrows():
            winner = " <-- BEST" if row['ROC-AUC'] == comp['ROC-AUC'].max() else ""
            print(f"  {row['Model']:<25} {row['Accuracy']:>9.2%} {row['Precision']:>9.2%} "
                  f"{row['Recall']:>9.2%} {row['ROC-AUC']:>9.2%}{winner}")

    # Load business impact
    if os.path.exists(IMPACT_PATH):
        with open(IMPACT_PATH) as f:
            impact = json.load(f)
        print_subheader("BUSINESS IMPACT")
        print(f"  High-Risk Identified:  {impact['high_risk_customers']}")
        print(f"  Churners Caught:       {impact['actual_churners_caught']} ({impact['catch_rate']:.1%})")
        print(f"  Revenue Saved:         ${impact['revenue_saved']:,.0f}")
        print(f"  Net Benefit:           ${impact['net_benefit']:,.0f}")
        print(f"  ROI:                   {impact['roi']:.2f}x")


def show_top_features():
    """Display top predictive features."""
    if os.path.exists(IMPORTANCE_PATH):
        fi = pd.read_csv(IMPORTANCE_PATH)
        print_subheader("TOP 10 CHURN PREDICTORS")
        for i, row in fi.head(10).iterrows():
            bar = '#' * int(row['importance_pct'])
            print(f"  {i+1:>2}. {row['feature']:<20} {row['importance_pct']:>5.1f}%  {bar}")


def run_sample_predictions(model, scaler, label_encoders, feature_names):
    """Run predictions on sample customer profiles."""
    print_header("SAMPLE CUSTOMER PREDICTIONS")

    sample_customers = [
        {
            "name": "HIGH-RISK PROFILE",
            "data": {
                "customerID": "DEMO-001", "gender": "Male", "SeniorCitizen": 0,
                "Partner": "No", "Dependents": "No", "tenure": 3,
                "PhoneService": "Yes", "MultipleLines": "No",
                "InternetService": "Fiber optic", "OnlineSecurity": "No",
                "OnlineBackup": "No", "DeviceProtection": "No",
                "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
                "Contract": "Month-to-month", "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 95.50, "TotalCharges": 286.50,
            }
        },
        {
            "name": "MEDIUM-RISK PROFILE",
            "data": {
                "customerID": "DEMO-002", "gender": "Female", "SeniorCitizen": 0,
                "Partner": "Yes", "Dependents": "No", "tenure": 18,
                "PhoneService": "Yes", "MultipleLines": "Yes",
                "InternetService": "Fiber optic", "OnlineSecurity": "No",
                "OnlineBackup": "Yes", "DeviceProtection": "No",
                "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "No",
                "Contract": "Month-to-month", "PaperlessBilling": "Yes",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 85.25, "TotalCharges": 1534.50,
            }
        },
        {
            "name": "LOW-RISK PROFILE",
            "data": {
                "customerID": "DEMO-003", "gender": "Female", "SeniorCitizen": 0,
                "Partner": "Yes", "Dependents": "Yes", "tenure": 60,
                "PhoneService": "Yes", "MultipleLines": "No",
                "InternetService": "DSL", "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes", "DeviceProtection": "Yes",
                "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
                "Contract": "Two year", "PaperlessBilling": "No",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 55.00, "TotalCharges": 3300.00,
            }
        },
    ]

    for customer in sample_customers:
        name = customer["name"]
        data = customer["data"]

        churn_prob, prediction = predict_single(
            data, model, scaler, label_encoders, feature_names
        )
        risk, _ = get_risk_level(churn_prob)
        recs = get_recommendations(data, churn_prob)

        print(f"\n  {'_'*50}")
        print(f"  Customer: {name}")
        print(f"  {'_'*50}")
        print(f"    Tenure:          {data['tenure']} months")
        print(f"    Monthly Charges: ${data['MonthlyCharges']:.2f}")
        print(f"    Contract:        {data['Contract']}")
        print(f"    Internet:        {data['InternetService']}")
        print(f"    Tech Support:    {data['TechSupport']}")
        print(f"    Payment Method:  {data['PaymentMethod']}")
        print()
        print(f"    >> Churn Probability: {churn_prob:.1%}")
        print(f"    >> Risk Level:        {risk}")
        print(f"    >> Prediction:        {'WILL CHURN' if prediction == 1 else 'WILL STAY'}")
        print()
        print(f"    Retention Recommendations:")
        for rec in recs:
            print(f"      - {rec}")


def run_batch_predictions(model, scaler, label_encoders, feature_names):
    """Run predictions on real data from the dataset."""
    print_header("BATCH PREDICTIONS (Real Customers)")

    df = pd.read_csv(DATA_PATH)

    # Take a random sample of 20 customers for variety
    sample = df.sample(n=20, random_state=42).copy()

    df_eng = engineer_features(sample)
    df_enc = encode_features(df_eng, label_encoders)

    ids = sample['customerID'].values
    actual_churn = sample['Churn'].values

    for col in ['customerID', 'Churn']:
        if col in df_enc.columns:
            df_enc = df_enc.drop(columns=[col])

    for feat in feature_names:
        if feat not in df_enc.columns:
            df_enc[feat] = 0

    X = df_enc[feature_names]
    X_scaled = scaler.transform(X)

    probs = model.predict_proba(X_scaled)[:, 1]
    preds = model.predict(X_scaled)

    print(f"\n  {'Customer ID':<15} {'Actual':<8} {'Predicted':<10} {'Probability':>11}  {'Risk'}")
    print(f"  {'-'*60}")

    correct = 0
    for i in range(len(ids)):
        risk, marker = get_risk_level(probs[i])
        pred_label = "Churn" if preds[i] == 1 else "Stay"
        actual_label = "Churn" if actual_churn[i] == "Yes" else "Stay"
        match = "OK" if pred_label == actual_label else "MISS"
        if pred_label == actual_label:
            correct += 1
        print(f"  {ids[i]:<15} {actual_churn[i]:<8} {pred_label:<10} {probs[i]:>10.1%}  {risk}  [{match}]")

    accuracy = correct / len(ids) * 100
    print(f"\n  Sample Accuracy: {correct}/{len(ids)} = {accuracy:.1f}%")

    # Summary stats
    high_risk = (probs >= 0.7).sum()
    medium_risk = ((probs >= 0.4) & (probs < 0.7)).sum()
    low_risk = (probs < 0.4).sum()
    print(f"\n  Risk Distribution:")
    print(f"    HIGH:   {high_risk} customers")
    print(f"    MEDIUM: {medium_risk} customers")
    print(f"    LOW:    {low_risk} customers")


def main():
    """Run the complete demo."""
    # Load model
    model, scaler, label_encoders, feature_names = load_artifacts()

    # Show model performance
    show_model_summary()

    # Show top features
    show_top_features()

    # Sample predictions
    run_sample_predictions(model, scaler, label_encoders, feature_names)

    # Batch predictions on real data
    run_batch_predictions(model, scaler, label_encoders, feature_names)

    # Final summary
    print_header("DEMO COMPLETE")
    print(f"  Model: Gradient Boosting Classifier")
    print(f"  ROC-AUC: 77.93%  |  Recall: 84.17%  |  ROI: 9.57x")
    print(f"\n  Next Steps:")
    print(f"    - python train_model.py       (retrain model)")
    print(f"    - streamlit run dashboard_app.py  (launch dashboard)")
    print()


if __name__ == "__main__":
    main()
