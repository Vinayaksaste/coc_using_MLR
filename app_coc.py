from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load ML model and scaler
model = pickle.load(open("model/coc_war_ridge_model.pkl", "rb"))
scaler = pickle.load(open("model/coc_war_scaler.pkl", "rb"))

# Clash of Clans constraints by Town Hall
TH_RULES = {
    9:  {"hero": 60,  "spell": 9,  "army": 6},
    10: {"hero": 80,  "spell": 10, "army": 7},
    11: {"hero": 110, "spell": 11, "army": 8},
    12: {"hero": 140, "spell": 11, "army": 9},
    13: {"hero": 180, "spell": 12, "army": 10},
    14: {"hero": 200, "spell": 12, "army": 10},
    15: {"hero": 220, "spell": 12, "army": 10},
}

def clamp(val, min_v, max_v):
    return max(min(val, max_v), min_v)

@app.route("/", methods=["GET", "POST"])
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    form_data = {}

    if request.method == "POST":
        try:
            attacker_th = int(request.form.get("attacker_th"))
            defender_th = int(request.form.get("defender_th"))

            rules = TH_RULES[attacker_th]

            hero_total = clamp(
                float(request.form.get("hero_total")),
                rules["hero"] * 0.4,
                rules["hero"]
            )

            spell_capacity = clamp(
                float(request.form.get("spell_capacity")),
                rules["spell"] * 0.6,
                rules["spell"]
            )

            army_strength = clamp(
                float(request.form.get("army_strength")),
                rules["army"] * 0.6,
                rules["army"]
            )

            destruction_pct = clamp(
                float(request.form.get("destruction_pct")), 0, 100
            )

            attack_time_sec = clamp(
                float(request.form.get("attack_time_sec")), 60, 240
            )

            th_diff = attacker_th - defender_th

            features = np.array([[
                attacker_th,
                defender_th,
                th_diff,
                hero_total,
                army_strength,
                spell_capacity,
                destruction_pct,
                attack_time_sec
            ]])

            features_scaled = scaler.transform(features)
            raw_pred = model.predict(features_scaled)[0]

            # ✅ DISCRETE STAR PREDICTION (0–3 only)
            prediction = int(round(raw_pred))
            prediction = max(0, min(prediction, 3))

            # ✅ Store values to repopulate form
            form_data = {
                "attacker_th": attacker_th,
                "defender_th": defender_th,
                "hero_total": hero_total,
                "spell_capacity": spell_capacity,
                "army_strength": army_strength,
                "destruction_pct": destruction_pct,
                "attack_time_sec": attack_time_sec,
            }

        except Exception as e:
            print("Error:", e)

    return render_template(
        "coc_index.html",
        prediction=prediction,
        form_data=form_data
    )


if __name__ == "__main__":
    app.run(debug=True)
