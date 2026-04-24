"""
===================================================
Multiple Disease Prediction - Model Training Script
===================================================
This script trains ML models for 3 diseases:
1. Diabetes
2. Heart Disease
3. Parkinson's Disease

Run this FIRST before launching the web app.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# UTILITY: Save model and scaler using pickle
# ─────────────────────────────────────────────
def save_model(model, scaler, filename):
    """Save trained model and scaler to the models/ folder."""
    os.makedirs('models', exist_ok=True)
    with open(f'models/{filename}_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open(f'models/{filename}_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print(f"  ✅ Model saved: models/{filename}_model.pkl")
    print(f"  ✅ Scaler saved: models/{filename}_scaler.pkl")


def evaluate_model(model, X_test, y_test, disease_name):
    """Print evaluation metrics for a trained model."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n  📊 {disease_name} Model Evaluation:")
    print(f"     Accuracy : {acc * 100:.2f}%")
    print(f"     Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
    print(f"     Classification Report:\n{classification_report(y_test, y_pred)}")
    return acc


# ═══════════════════════════════════════════════
# DISEASE 1: DIABETES PREDICTION
# Dataset: Pima Indians Diabetes Dataset
# Features: 8 medical measurements
# ═══════════════════════════════════════════════
def train_diabetes_model():
    print("\n" + "="*50)
    print("🩺 Training Diabetes Prediction Model...")
    print("="*50)

    # ── Generate synthetic data that mirrors the real Pima dataset ──
    # (Replace this section with: df = pd.read_csv('datasets/diabetes.csv')
    #  when you have the real dataset from Kaggle)
    np.random.seed(42)
    n = 768

    # Simulate realistic feature distributions
    pregnancies     = np.random.randint(0, 18, n)
    glucose         = np.random.normal(121, 32, n).clip(0, 200)
    blood_pressure  = np.random.normal(69, 19, n).clip(0, 122)
    skin_thickness  = np.random.normal(20, 16, n).clip(0, 99)
    insulin         = np.random.normal(80, 115, n).clip(0, 846)
    bmi             = np.random.normal(32, 7.9, n).clip(0, 67)
    dpf             = np.random.uniform(0.08, 2.42, n)   # diabetes pedigree
    age             = np.random.randint(21, 82, n)

    # Build outcome: higher glucose + bmi + age → more likely diabetic
    score = (glucose/200)*0.4 + (bmi/67)*0.25 + (age/82)*0.2 + (pregnancies/18)*0.15
    outcome = (score + np.random.normal(0, 0.1, n) > 0.45).astype(int)

    df = pd.DataFrame({
        'Pregnancies': pregnancies,
        'Glucose': glucose,
        'BloodPressure': blood_pressure,
        'SkinThickness': skin_thickness,
        'Insulin': insulin,
        'BMI': bmi,
        'DiabetesPedigreeFunction': dpf,
        'Age': age,
        'Outcome': outcome
    })

    print(f"  Dataset shape: {df.shape}")
    print(f"  Diabetic cases: {df['Outcome'].sum()} | Non-diabetic: {(df['Outcome']==0).sum()}")

    # ── Features & Target ──
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    # ── Train/Test Split ──
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Scaling: normalize features to same range ──
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # ── Model: Random Forest (handles non-linear patterns well) ──
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        random_state=42
    )
    model.fit(X_train_scaled, y_train)

    acc = evaluate_model(model, X_test_scaled, y_test, "Diabetes")
    save_model(model, scaler, "diabetes")
    return acc


# ═══════════════════════════════════════════════
# DISEASE 2: HEART DISEASE PREDICTION
# Dataset: Cleveland Heart Disease Dataset
# Features: 13 clinical measurements
# ═══════════════════════════════════════════════
def train_heart_model():
    print("\n" + "="*50)
    print("❤️  Training Heart Disease Prediction Model...")
    print("="*50)

    # ── Generate synthetic data mirroring Cleveland dataset ──
    # (Replace with: df = pd.read_csv('datasets/heart.csv'))
    np.random.seed(123)
    n = 303

    age        = np.random.randint(29, 78, n)
    sex        = np.random.randint(0, 2, n)           # 0=female, 1=male
    cp         = np.random.randint(0, 4, n)           # chest pain type
    trestbps   = np.random.normal(131, 17, n).clip(94, 200)  # resting BP
    chol       = np.random.normal(246, 52, n).clip(126, 564) # cholesterol
    fbs        = np.random.randint(0, 2, n)           # fasting blood sugar
    restecg    = np.random.randint(0, 3, n)           # ECG results
    thalach    = np.random.normal(150, 23, n).clip(71, 202)  # max heart rate
    exang      = np.random.randint(0, 2, n)           # exercise angina
    oldpeak    = np.random.uniform(0, 6.2, n)         # ST depression
    slope      = np.random.randint(0, 3, n)           # slope of ST
    ca         = np.random.randint(0, 5, n)           # major vessels
    thal       = np.random.randint(0, 4, n)           # thalassemia

    # Score: older + high BP + low max HR → higher risk
    score = (age/78)*0.3 + (trestbps/200)*0.2 + (1 - thalach/202)*0.25 + \
            (chol/564)*0.1 + (oldpeak/6.2)*0.15
    target = (score + np.random.normal(0, 0.08, n) > 0.42).astype(int)

    df = pd.DataFrame({
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps,
        'chol': chol, 'fbs': fbs, 'restecg': restecg, 'thalach': thalach,
        'exang': exang, 'oldpeak': oldpeak, 'slope': slope, 'ca': ca,
        'thal': thal, 'target': target
    })

    print(f"  Dataset shape: {df.shape}")
    print(f"  Heart disease cases: {df['target'].sum()} | Healthy: {(df['target']==0).sum()}")

    X = df.drop('target', axis=1)
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # ── Model: Gradient Boosting (strong for tabular medical data) ──
    model = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=4,
        random_state=42
    )
    model.fit(X_train_scaled, y_train)

    acc = evaluate_model(model, X_test_scaled, y_test, "Heart Disease")
    save_model(model, scaler, "heart")
    return acc


# ═══════════════════════════════════════════════
# DISEASE 3: PARKINSON'S DISEASE PREDICTION
# Dataset: UCI Parkinson's Dataset
# Features: 22 voice measurements (biomedical)
# ═══════════════════════════════════════════════
def train_parkinsons_model():
    print("\n" + "="*50)
    print("🧠 Training Parkinson's Disease Prediction Model...")
    print("="*50)

    # ── Generate synthetic data mirroring UCI Parkinson's dataset ──
    # (Replace with: df = pd.read_csv('datasets/parkinsons.csv'))
    np.random.seed(7)
    n = 195

    # Voice measurement features (highly technical biomedical signals)
    fo           = np.random.normal(154, 41, n).clip(88, 260)    # avg vocal freq
    fhi          = np.random.normal(197, 92, n).clip(102, 592)   # max vocal freq
    flo          = np.random.normal(116, 44, n).clip(65, 240)    # min vocal freq
    jitter_pct   = np.random.uniform(0.001, 0.033, n)
    jitter_abs   = np.random.uniform(0.000007, 0.00026, n)
    rap          = np.random.uniform(0.0007, 0.022, n)
    ppq          = np.random.uniform(0.0007, 0.02, n)
    ddp          = np.random.uniform(0.002, 0.065, n)
    shimmer      = np.random.uniform(0.009, 0.12, n)
    shimmer_db   = np.random.uniform(0.085, 1.1, n)
    apq3         = np.random.uniform(0.004, 0.057, n)
    apq5         = np.random.uniform(0.005, 0.08, n)
    apq          = np.random.uniform(0.007, 0.14, n)
    dda          = np.random.uniform(0.013, 0.17, n)
    nhr          = np.random.uniform(0.00065, 0.31, n)
    hnr          = np.random.normal(21.9, 4.3, n).clip(8.4, 33.0)
    rpde         = np.random.uniform(0.26, 0.69, n)
    dfa          = np.random.uniform(0.57, 0.83, n)
    spread1      = np.random.uniform(-7.96, -2.43, n)
    spread2      = np.random.uniform(0.006, 0.45, n)
    d2           = np.random.uniform(1.42, 3.67, n)
    ppe          = np.random.uniform(0.044, 0.53, n)

    # Parkinson's patients tend to have higher jitter/shimmer, lower HNR
    score = (jitter_pct/0.033)*0.25 + (shimmer/0.12)*0.25 + \
            (1 - hnr/33)*0.25 + (nhr/0.31)*0.25
    status = (score + np.random.normal(0, 0.08, n) > 0.42).astype(int)

    df = pd.DataFrame({
        'MDVP:Fo(Hz)': fo, 'MDVP:Fhi(Hz)': fhi, 'MDVP:Flo(Hz)': flo,
        'MDVP:Jitter(%)': jitter_pct, 'MDVP:Jitter(Abs)': jitter_abs,
        'MDVP:RAP': rap, 'MDVP:PPQ': ppq, 'Jitter:DDP': ddp,
        'MDVP:Shimmer': shimmer, 'MDVP:Shimmer(dB)': shimmer_db,
        'Shimmer:APQ3': apq3, 'Shimmer:APQ5': apq5, 'MDVP:APQ': apq,
        'Shimmer:DDA': dda, 'NHR': nhr, 'HNR': hnr,
        'RPDE': rpde, 'DFA': dfa, 'spread1': spread1,
        'spread2': spread2, 'D2': d2, 'PPE': ppe,
        'status': status
    })

    print(f"  Dataset shape: {df.shape}")
    print(f"  Parkinson's cases: {df['status'].sum()} | Healthy: {(df['status']==0).sum()}")

    X = df.drop('status', axis=1)
    y = df['status']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # ── Model: SVM with RBF kernel (excellent for high-dim medical data) ──
    model = SVC(
        kernel='rbf',
        C=10,
        gamma='scale',
        probability=True,
        random_state=42
    )
    model.fit(X_train_scaled, y_train)

    acc = evaluate_model(model, X_test_scaled, y_test, "Parkinson's Disease")
    save_model(model, scaler, "parkinsons")
    return acc


# ══════════════════════════
# MAIN: Train all 3 models
# ══════════════════════════
if __name__ == "__main__":
    print("\n" + "🏥 " * 15)
    print("  MULTIPLE DISEASE PREDICTION — MODEL TRAINING")
    print("🏥 " * 15)

    results = {}
    results['Diabetes']    = train_diabetes_model()
    results['Heart']       = train_heart_model()
    results['Parkinsons']  = train_parkinsons_model()

    print("\n" + "="*50)
    print("📈 FINAL ACCURACY SUMMARY")
    print("="*50)
    for disease, acc in results.items():
        bar = "█" * int(acc * 20)
        print(f"  {disease:<15} {acc*100:5.2f}%  {bar}")

    print("\n✅ All models trained and saved to models/ folder!")
    print("🚀 Now run:  streamlit run app.py")
