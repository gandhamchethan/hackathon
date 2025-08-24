# 🏥 Hospital LOS (Length of Stay) Prediction

This project predicts **patient Length of Stay (LOS)** at the time of admission using machine learning models (Random Forest & XGBoost).  
It also estimates **treatment cost** based on predicted LOS, department, and illness severity, along with **bias diagnostics** for fairness analysis.

---

## 📂 Repository Structure

| File | Description |
|------|-------------|
| `app.py` | Streamlit web application to interactively predict LOS and estimated cost. |
| `healthcare_los_prediction.ipynb` | Jupyter Notebook containing data preprocessing, model training, evaluation, cost estimation, and bias diagnostics. |
| `hospital_los_prediction.pptx` | Presentation slides summarizing the project, methods, and results. |
| `README.md` | Project documentation (this file). |

---

## ⚙️ Features

- Preprocess healthcare dataset (age ranges, categorical encoding, missing value handling).
- Train/test split with class balancing.
- **Models**: Random Forest and XGBoost.
- Evaluation with classification reports and confusion matrices.
- Feature importance plots for explainability.
- Cost estimation model (department × severity × predicted LOS).
- Bias diagnostics (over/under-prediction analysis by Age & Severity groups).
- **Streamlit App** (`app.py`) for a user-friendly web interface.

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/Mahesh4742/HACKATHON.git
cd HACKTHON
