"""
Customer Churn Prediction - Complete Training Pipeline
======================================================
Trains 4 ML models, compares performance, saves the best model and artifacts.

Usage:
    python train_model.py
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
import numpy as np
import joblib
import json
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)

# ============================================================
# Configuration
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'telco_churn.csv')
RANDOM_STATE = 42
TEST_SIZE = 0.2


def print_header(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def load_data():
    """Load and inspect the dataset."""
    print_header("STEP 1: DATA LOADING")
    df = pd.read_csv(DATA_PATH)
    print(f"  Dataset: {DATA_PATH}")
    print(f"  Shape: {df.shape[0]} customers x {df.shape[1]} features")
    print(f"  Columns: {list(df.columns)}")

    # Check target distribution
    churn_counts = df['Churn'].value_counts()
    print(f"\n  Churn Distribution:")
    for val, count in churn_counts.items():
        pct = count / len(df) * 100
        print(f"    {val}: {count} ({pct:.1f}%)")
    return df


def clean_data(df):
    """Clean and preprocess raw data."""
    print_header("STEP 2: DATA CLEANING")
    df = df.copy()

    # Convert TotalCharges to numeric (some have spaces)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    null_count = df['TotalCharges'].isnull().sum()
    print(f"  TotalCharges null values: {null_count}")
    df['TotalCharges'] = df['TotalCharges'].fillna(0)

    # Drop customerID (not a feature)
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
        print("  Dropped customerID column")

    # Encode target variable
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    print(f"  Encoded Churn: Yes=1, No=0")
    print(f"  Clean dataset shape: {df.shape}")
    return df


def engineer_features(df):
    """Create derived features for better prediction."""
    print_header("STEP 3: FEATURE ENGINEERING")
    df = df.copy()
    initial_cols = len(df.columns)

    # --- Monetary Features ---
    df['AvgMonthlyCharge'] = df['TotalCharges'] / (df['tenure'] + 1)
    df['ChargeRatio'] = df['MonthlyCharges'] / (df['TotalCharges'] + 1)

    # --- Service Features ---
    service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                    'TechSupport', 'StreamingTV', 'StreamingMovies']
    df['ServiceScore'] = df[service_cols].apply(
        lambda x: (x == 'Yes').sum(), axis=1
    )

    # --- Binary Indicators ---
    df['HasTechSupport'] = (df['TechSupport'] == 'Yes').astype(int)
    df['HasInternet'] = (df['InternetService'] != 'No').astype(int)
    df['IsFiber'] = (df['InternetService'] == 'Fiber optic').astype(int)
    df['IsMonthToMonth'] = (df['Contract'] == 'Month-to-month').astype(int)
    df['HasLongContract'] = df['Contract'].isin(['One year', 'Two year']).astype(int)

    # --- Tenure Grouping ---
    df['TenureGroup'] = pd.cut(
        df['tenure'],
        bins=[0, 12, 24, 48, 72],
        labels=[0, 1, 2, 3],
        include_lowest=True
    ).astype(float).fillna(0).astype(int)

    df['IsNewCustomer'] = (df['tenure'] <= 12).astype(int)

    new_features = len(df.columns) - initial_cols
    print(f"  Created {new_features} new features")
    print(f"  Total features: {len(df.columns)}")
    print(f"  New features: AvgMonthlyCharge, ChargeRatio, ServiceScore,")
    print(f"    HasTechSupport, HasInternet, IsFiber, IsMonthToMonth,")
    print(f"    HasLongContract, TenureGroup, IsNewCustomer")
    return df


def encode_categoricals(df):
    """Label encode all categorical columns."""
    print_header("STEP 4: ENCODING CATEGORICAL FEATURES")
    df = df.copy()
    label_encoders = {}
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    print(f"  Categorical columns ({len(categorical_cols)}): {categorical_cols}")

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"    {col}: {list(le.classes_)}")

    return df, label_encoders


def split_and_scale(df):
    """Split data and scale features."""
    print_header("STEP 5: TRAIN/TEST SPLIT & SCALING")

    X = df.drop(columns=['Churn'])
    y = df['Churn']

    feature_names = list(X.columns)
    print(f"  Features: {len(feature_names)}")
    print(f"  Target: Churn")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"  Train set: {X_train.shape[0]} samples")
    print(f"  Test set:  {X_test.shape[0]} samples")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"  Scaling: StandardScaler applied")
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names


def train_models(X_train, y_train):
    """Train 4 different ML models."""
    print_header("STEP 6: MODEL TRAINING")
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        'Decision Tree': DecisionTreeClassifier(random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1,
            max_depth=3, random_state=RANDOM_STATE
        ),
    }

    trained_models = {}
    for name, model in models.items():
        print(f"  Training {name}...", end='')
        model.fit(X_train, y_train)
        trained_models[name] = model
        print(f" Done!")

    return trained_models


def evaluate_models(trained_models, X_test, y_test):
    """Evaluate all models and return comparison DataFrame."""
    print_header("STEP 7: MODEL EVALUATION")
    results = []

    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc = roc_auc_score(y_test, y_prob)

        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ROC-AUC': roc,
        })

        print(f"\n  {name}:")
        print(f"    Accuracy:  {acc:.4f}")
        print(f"    Precision: {prec:.4f}")
        print(f"    Recall:    {rec:.4f}")
        print(f"    F1-Score:  {f1:.4f}")
        print(f"    ROC-AUC:   {roc:.4f}")

    comparison = pd.DataFrame(results)
    return comparison


def select_best_model(comparison, trained_models, X_test, y_test):
    """Select the best model based on ROC-AUC."""
    print_header("STEP 8: BEST MODEL SELECTION")

    best_idx = comparison['ROC-AUC'].idxmax()
    best_name = comparison.loc[best_idx, 'Model']
    best_model = trained_models[best_name]
    best_roc = comparison.loc[best_idx, 'ROC-AUC']

    print(f"  Winner: {best_name}")
    print(f"  ROC-AUC: {best_roc:.4f}")

    # Confusion matrix
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n  Confusion Matrix:")
    print(f"                    Predicted Stay   Predicted Churn")
    print(f"    Actual Stay      {cm[0][0]:>8}          {cm[0][1]:>8}")
    print(f"    Actual Churn     {cm[1][0]:>8}          {cm[1][1]:>8}")

    # Classification report
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Stay', 'Churn']))

    return best_name, best_model


def compute_feature_importance(best_model, feature_names):
    """Extract feature importance from the best model."""
    print_header("STEP 9: FEATURE IMPORTANCE")

    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
    else:
        importances = np.abs(best_model.coef_[0])

    fi_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances,
        'importance_pct': importances * 100
    }).sort_values('importance', ascending=False).reset_index(drop=True)

    print(f"\n  Top 10 Features:")
    for i, row in fi_df.head(10).iterrows():
        bar = '#' * int(row['importance_pct'])
        print(f"    {i+1:>2}. {row['feature']:<20} {row['importance_pct']:>5.1f}%  {bar}")

    return fi_df


def compute_business_impact(best_model, X_test, y_test):
    """Calculate business impact metrics."""
    print_header("STEP 10: BUSINESS IMPACT ANALYSIS")

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    revenue_per_customer = 1200  # Annual
    retention_cost = 50          # Per customer
    retention_success = 0.60     # 60% success rate

    high_risk = (y_pred == 1).sum()
    churners_caught = ((y_pred == 1) & (y_test == 1)).sum()
    catch_rate = recall_score(y_test, y_pred)
    customers_saved = int(churners_caught * retention_success)
    revenue_saved = customers_saved * revenue_per_customer
    campaign_cost = high_risk * retention_cost
    net_benefit = revenue_saved - campaign_cost
    roi = revenue_saved / campaign_cost if campaign_cost > 0 else 0

    impact = {
        'high_risk_customers': int(high_risk),
        'actual_churners_caught': int(churners_caught),
        'catch_rate': float(catch_rate),
        'retention_success_rate': retention_success,
        'customers_saved': int(customers_saved),
        'revenue_saved': float(revenue_saved),
        'retention_cost': float(campaign_cost),
        'net_benefit': float(net_benefit),
        'roi': float(roi),
    }

    print(f"  High-Risk Identified:    {high_risk}")
    print(f"  Churners Caught:         {churners_caught} ({catch_rate:.1%})")
    print(f"  Customers Saved:         {customers_saved}")
    print(f"  Revenue Saved:           ${revenue_saved:,.0f}")
    print(f"  Campaign Cost:           ${campaign_cost:,.0f}")
    print(f"  Net Benefit:             ${net_benefit:,.0f}")
    print(f"  ROI:                     {roi:.2f}x")

    return impact


def save_artifacts(best_model, scaler, label_encoders, feature_names,
                   comparison, fi_df, impact):
    """Save all model artifacts and reports."""
    print_header("STEP 11: SAVING ARTIFACTS")

    # Model artifacts
    joblib.dump(best_model, os.path.join(BASE_DIR, 'churn_model.pkl'))
    print(f"  Saved: churn_model.pkl")

    joblib.dump(scaler, os.path.join(BASE_DIR, 'scaler (3).pkl'))
    print(f"  Saved: scaler (3).pkl")

    joblib.dump(label_encoders, os.path.join(BASE_DIR, 'label_encoders.pkl'))
    print(f"  Saved: label_encoders.pkl")

    joblib.dump(feature_names, os.path.join(BASE_DIR, 'feature_names.pkl'))
    print(f"  Saved: feature_names.pkl")

    # Reports
    comparison.to_csv(os.path.join(BASE_DIR, 'model_comparison (2).csv'), index=False)
    print(f"  Saved: model_comparison (2).csv")

    fi_df.to_csv(os.path.join(BASE_DIR, 'feature_importance (2).csv'), index=False)
    print(f"  Saved: feature_importance (2).csv")

    with open(os.path.join(BASE_DIR, 'business_impact.json'), 'w') as f:
        json.dump(impact, f, indent=2)
    print(f"  Saved: business_impact.json")


def main():
    """Run the complete training pipeline."""
    print("\n" + "=" * 60)
    print("  CUSTOMER CHURN PREDICTION - TRAINING PIPELINE")
    print("  " + "=" * 56)
    print()

    # Step 1: Load
    df = load_data()

    # Step 2: Clean
    df = clean_data(df)

    # Step 3: Feature engineering
    df = engineer_features(df)

    # Step 4: Encode categoricals
    df, label_encoders = encode_categoricals(df)

    # Step 5: Split and scale
    X_train, X_test, y_train, y_test, scaler, feature_names = split_and_scale(df)

    # Step 6: Train models
    trained_models = train_models(X_train, y_train)

    # Step 7: Evaluate
    comparison = evaluate_models(trained_models, X_test, y_test)

    # Step 8: Select best
    best_name, best_model = select_best_model(comparison, trained_models, X_test, y_test)

    # Step 9: Feature importance
    fi_df = compute_feature_importance(best_model, feature_names)

    # Step 10: Business impact
    impact = compute_business_impact(best_model, X_test, y_test)

    # Step 11: Save
    save_artifacts(best_model, scaler, label_encoders, feature_names,
                   comparison, fi_df, impact)

    # Final summary
    print_header("TRAINING COMPLETE!")
    print(f"  Best Model: {best_name}")
    print(f"  ROC-AUC:    {comparison.loc[comparison['ROC-AUC'].idxmax(), 'ROC-AUC']:.4f}")
    print(f"  Net Benefit: ${impact['net_benefit']:,.0f}")
    print(f"  ROI:         {impact['roi']:.2f}x")
    print(f"\n  Next: Run 'python demo_predictions.py' for predictions")
    print(f"        Run 'streamlit run dashboard_app.py' for dashboard")
    print()


if __name__ == '__main__':
    main()
