# 🏰 Clash of Clans – War Stars Predictor

A machine learning–powered web application that predicts the number of stars (0–3) a player can earn in a Clash of Clans war attack based on attack setup and performance metrics.

---

## 🚀 Features
- ML-based War Stars prediction (0–3 ⭐)
- Game-aware input constraints based on Town Hall level
- Ridge Regression model with feature scaling
- Responsive UI (mobile, laptop, desktop)
- Real-time input validation
- Clean Flask backend

---

## 🧠 Machine Learning Details
- Model: Multiple Linear Regression + Ridge Regularization
- Features:
  - Attacker & Defender Town Hall
  - Town Hall difference
  - Total hero levels
  - Army strength
  - Spell capacity
  - Destruction percentage
  - Attack duration
- Evaluation:
  - R² ≈ 0.55–0.70
  - MAE ≈ 0.4–0.6 stars

---

## 🖥️ Tech Stack
- Python
- Flask
- Scikit-learn
- HTML / CSS / JavaScript
- Matplotlib & Seaborn

---

## ▶️ How to Run Locally

```bash
git clone https://github.com/your-username/coc-war-stars-predictor.git
cd coc-war-stars-predictor
pip install -r requirements.txt
python app_coc.py
