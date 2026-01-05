import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

# =============================
# 1. Load dataset
# =============================
df = pd.read_csv("data/coc_war_data.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# =============================
# 2. Basic Info
# =============================
print("\nData Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# =============================
# 3. Distribution of Stars
# =============================
plt.figure(figsize=(6,4))
sns.countplot(x="stars", data=df)
plt.title("Distribution of War Stars")
plt.xlabel("Stars")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# =============================
# 4. Destruction % vs Stars
# =============================
plt.figure(figsize=(6,4))
sns.boxplot(x="stars", y="destruction_pct", data=df)
plt.title("Destruction Percentage vs Stars")
plt.xlabel("Stars")
plt.ylabel("Destruction %")
plt.tight_layout()
plt.show()

# =============================
# 5. Town Hall Difference vs Stars
# =============================
df["th_diff"] = df["attacker_th"] - df["defender_th"]

plt.figure(figsize=(6,4))
sns.boxplot(x="stars", y="th_diff", data=df)
plt.title("Town Hall Difference vs Stars")
plt.xlabel("Stars")
plt.ylabel("TH Difference (Attacker - Defender)")
plt.tight_layout()
plt.show()

# =============================
# 6. Hero Strength vs Stars
# =============================
plt.figure(figsize=(6,4))
sns.boxplot(x="stars", y="hero_total", data=df)
plt.title("Hero Strength vs Stars")
plt.xlabel("Stars")
plt.ylabel("Total Hero Levels")
plt.tight_layout()
plt.show()

# =============================
# 7. Army Strength vs Stars
# =============================
plt.figure(figsize=(6,4))
sns.boxplot(x="stars", y="army_strength", data=df)
plt.title("Army Strength vs Stars")
plt.xlabel("Stars")
plt.ylabel("Army Strength")
plt.tight_layout()
plt.show()

# =============================
# 8. Correlation Heatmap
# =============================
plt.figure(figsize=(9,6))
corr = df.drop(columns=["stars"]).corr()

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()
