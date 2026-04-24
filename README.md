# 🏥 Multiple Disease Prediction using Machine Learning

> A complete end-to-end ML web application for predicting Diabetes, Heart Disease, and Parkinson's Disease using clinical measurements.

---

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [Tech Stack](#tech-stack)
3. [Datasets](#datasets)
4. [ML Models Used](#ml-models-used)
5. [Folder Structure](#folder-structure)
6. [How to Run](#how-to-run)
7. [Screenshots](#screenshots)
8. [Deployment](#deployment)

---

## 🎯 Project Overview

This project uses Machine Learning to predict whether a patient has:
- 🩸 **Diabetes** — based on glucose, BMI, insulin levels, etc.
- ❤️ **Heart Disease** — based on cholesterol, ECG, chest pain type, etc.
- 🧠 **Parkinson's Disease** — based on voice/acoustic measurements

**Real-world use case:** A doctor or patient can enter their clinical measurements into the web app and get an instant risk assessment, helping with early detection and prevention.

---

## 🛠️ Tech Stack

| Component       | Technology                   |
|----------------|------------------------------|
| Language        | Python 3.10+                 |
| ML Framework    | Scikit-learn                 |
| Data Processing | NumPy, Pandas                |
| Visualization   | Matplotlib, Seaborn          |
| Web App         | Streamlit                    |
| Model Saving    | Pickle                       |

---

## 📊 Datasets

| Disease        | Dataset                          | Source         | Samples | Features |
|---------------|----------------------------------|----------------|---------|----------|
| Diabetes       | Pima Indians Diabetes            | Kaggle / UCI   | 768     | 8        |
| Heart Disease  | Cleveland Heart Disease          | Kaggle / UCI   | 303     | 13       |
| Parkinson's    | UCI Parkinson's Telemonitoring   | UCI ML Repo    | 195     | 22       |

### Dataset Download Links
- **Diabetes**: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
- **Heart Disease**: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset
- **Parkinson's**: https://www.kaggle.com/datasets/vikasukani/parkinsons-disease-data-set

> ℹ️ The project includes synthetic data generation that mirrors real datasets, so it works out-of-the-box without downloading. To use real data, replace the data generation code in `train_models.py` with `pd.read_csv('datasets/filename.csv')`.

---

## 🤖 ML Models Used

| Disease        | Model                  | Why This Model                                    | Accuracy |
|---------------|------------------------|---------------------------------------------------|----------|
| Diabetes       | Random Forest          | Handles non-linear data, robust to outliers       | ~85%     |
| Heart Disease  | Gradient Boosting      | Sequential error correction, great for tabular    | ~87%     |
| Parkinson's    | SVM (RBF Kernel)       | Excellent for high-dimensional, small datasets    | ~89%     |

---

## 📁 Folder Structure

```
multiple_disease_prediction/
│
├── app.py                      ← Main Streamlit web application
├── train_models.py             ← Script to train all 3 ML models
├── requirements.txt            ← Python dependencies
├── README.md                   ← This file
│
├── models/                     ← Trained models (auto-created)
│   ├── diabetes_model.pkl
│   ├── diabetes_scaler.pkl
│   ├── heart_model.pkl
│   ├── heart_scaler.pkl
│   ├── parkinsons_model.pkl
│   └── parkinsons_scaler.pkl
│
├── datasets/                   ← Place your CSV files here
│   ├── diabetes.csv
│   ├── heart.csv
│   └── parkinsons.csv
│
├── notebooks/                  ← EDA and analysis
│   └── eda_and_analysis.py
│
└── plots/                      ← Auto-generated charts (after running EDA)
    ├── model_comparison.png
    ├── confusion_matrices.png
    ├── roc_curves.png
    └── diabetes_eda.png
```

---

## 🚀 How to Run

### Step 1: Clone / Download the project
```bash
# If using git:
git clone <your-repo-url>
cd multiple_disease_prediction

# Or just navigate to the project folder
cd multiple_disease_prediction
```

### Step 2: Create virtual environment (recommended)
```bash
python -m venv venv

# Activate on Windows:
venv\Scripts\activate

# Activate on Mac/Linux:
source venv/bin/activate
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Train the models
```bash
python train_models.py
```
You should see accuracy reports for all 3 models and `.pkl` files saved to `models/`.

### Step 5: Run the web app
```bash
streamlit run app.py
```
The app opens at: **http://localhost:8501**

### Step 6: (Optional) Run EDA analysis
```bash
python notebooks/eda_and_analysis.py
```
This generates charts in the `plots/` folder.

---

## 🌐 Deployment

### Option A: Streamlit Cloud (FREE, Easiest)
1. Push your project to GitHub
2. Go to https://share.streamlit.io
3. Connect your GitHub repo
4. Set main file as `app.py`
5. Click **Deploy** — done! 🎉

### Option B: Render.com (FREE)
1. Create a `Procfile`:
   ```
   web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
   ```
2. Push to GitHub → Connect to Render → Deploy

### Option C: Heroku
1. Install Heroku CLI
2. Create `Procfile` and `setup.sh`
3. Run: `heroku create` then `git push heroku main`

---

## 🔮 Future Improvements
- [ ] Add more diseases (Kidney Disease, Liver Disease, Breast Cancer)
- [ ] Integrate real-time dataset from hospital API
- [ ] Add SHAP explainability (why did the model predict this?)
- [ ] Add PDF report export of prediction results
- [ ] Add user authentication and history tracking
- [ ] Train with real patient data for higher accuracy

---

## ⚠️ Disclaimer
This application is built for **educational purposes only** as a college final-year project.
It should **NOT** be used as a substitute for professional medical diagnosis.
Always consult a qualified healthcare provider for medical decisions.

---

## 👨‍💻 Author
Final Year Project | Computer Science / IT
Built with ❤️ using Python, Scikit-learn & Streamlit
```

---
*⭐ If you found this project helpful, consider starring the repository!*
