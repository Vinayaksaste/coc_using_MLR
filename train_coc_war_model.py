import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import r2_score, mean_absolute_error

sns.set(style="whitegrid")

# =============================
# 1. Load dataset
# =============================
df = pd.read_csv("data/coc_war_data.csv")

# =============================
# 2. Feature engineering
# =============================
df["th_diff"] = df["attacker_th"] - df["defender_th"]

# =============================
# 3. Features & target
# =============================
X = df[
    [
        "attacker_th",
        "defender_th",
        "th_diff",
        "hero_total",
        "army_strength",
        "spell_capacity",
        "destruction_pct",
        "attack_time_sec",
    ]
]

y = df["stars"]

# =============================
# 4. Train-test split
# =============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =============================
# 5. Feature scaling
# =============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =============================
# 6. BASELINE: Multiple Linear Regression
# =============================
mlr = LinearRegression()
mlr.fit(X_train_scaled, y_train)

y_pred_mlr = mlr.predict(X_test_scaled)

print("\n🔹 Multiple Linear Regression")
print("R2 Score:", r2_score(y_test, y_pred_mlr))
print("MAE:", mean_absolute_error(y_test, y_pred_mlr))

# =============================
# 7. IMPROVED: Ridge Regression with CV
# =============================
alphas = [0.01, 0.1, 1, 10, 50, 100]
ridge = RidgeCV(alphas=alphas, cv=5)
ridge.fit(X_train_scaled, y_train)

y_pred_ridge = ridge.predict(X_test_scaled)

print("\n🔹 Ridge Regression")
print("Best alpha:", ridge.alpha_)
print("R2 Score:", r2_score(y_test, y_pred_ridge))
print("MAE:", mean_absolute_error(y_test, y_pred_ridge))

# =============================
# 8. Visualization: Actual vs Predicted
# =============================
plt.figure(figsize=(6, 4))
sns.scatterplot(x=y_test, y=y_pred_ridge)
plt.plot([0, 3], [0, 3], "r--")
plt.xlabel("Actual Stars")
plt.ylabel("Predicted Stars")
plt.title("Actual vs Predicted War Stars (Ridge)")
plt.tight_layout()
plt.show()

# =============================
# 9. Residual Analysis
# =============================
residuals = y_test - y_pred_ridge

plt.figure(figsize=(6, 4))
sns.histplot(residuals, bins=20, kde=True)
plt.title("Residual Distribution (Ridge)")
plt.xlabel("Prediction Error")
plt.tight_layout()
plt.show()

# =============================
# 10. Feature Importance (Coefficients)
# =============================
coef_df = pd.DataFrame(
    {
        "Feature": X.columns,
        "Coefficient": ridge.coef_,
    }
).sort_values(by="Coefficient", ascending=False)

print("\n🔹 Feature Importance (Ridge Coefficients)")
print(coef_df)

plt.figure(figsize=(8, 4))
sns.barplot(
    x="Coefficient",
    y="Feature",
    data=coef_df,
    palette="viridis",
)
plt.title("Feature Importance (Ridge Regression)")
plt.tight_layout()
plt.show()

# =============================
# 11. Save model & scaler
# =============================
with open("model/coc_war_ridge_model.pkl", "wb") as f:
    pickle.dump(ridge, f)

with open("model/coc_war_scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("\n✅ War Stars Prediction model saved successfully!")
