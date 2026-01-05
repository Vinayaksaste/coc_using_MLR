import pandas as pd
import numpy as np

np.random.seed(42)

rows = 500
data = []

for _ in range(rows):
    attacker_th = np.random.randint(9, 16)
    defender_th = np.random.randint(9, 16)

    # Hero levels depend on TH
    hero_total = np.random.randint(attacker_th * 4, attacker_th * 7)

    army_strength = np.random.randint(1, 11)

    spell_capacity = np.random.randint(7, 13)

    attack_time_sec = np.random.randint(120, 190)

    # Destruction logic
    base_destruction = np.random.normal(75, 15)

    # Adjust based on TH difference
    th_diff = attacker_th - defender_th
    base_destruction += th_diff * 5
    base_destruction += army_strength * 2
    base_destruction += (hero_total / 20)

    destruction_pct = np.clip(base_destruction, 0, 100)

    # Star logic (REALISTIC)
    if destruction_pct >= 90 and th_diff >= 0:
        stars = 3
    elif destruction_pct >= 70:
        stars = 2
    elif destruction_pct >= 40:
        stars = 1
    else:
        stars = 0

    # Noise (humans make mistakes)
    if np.random.rand() < 0.1:
        stars = max(0, stars - 1)

    data.append([
        attacker_th,
        defender_th,
        hero_total,
        army_strength,
        spell_capacity,
        destruction_pct,
        attack_time_sec,
        stars
    ])

df = pd.DataFrame(
    data,
    columns=[
        "attacker_th",
        "defender_th",
        "hero_total",
        "army_strength",
        "spell_capacity",
        "destruction_pct",
        "attack_time_sec",
        "stars"
    ]
)

df.to_csv("data/coc_war_data.csv", index=False)

print("✅ Dataset generated successfully!")
print(df.head())
print("Total rows:", len(df))
