import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Rookie RB Fantasy Predictor", layout="wide")
st.title("Rookie RB Fantasy Predictor")
st.markdown("Predicts a rookie running back's peak PPR points per game from his draft pick, for fantasy rookie drafts.")
st.caption("Only draft pick changes here; college stats, RAS and age are set to the typical (median) drafted RB.")

@st.cache_resource
def load():
    return joblib.load("model.pkl"), json.load(open("app_numbers.json"))

model, nums = load()

st.sidebar.header("Player")
pick = st.sidebar.slider("Draft pick (overall)", 1, 260, 64)

def draft_round(p):
    return min(7, (p - 1) // 32 + 1)

# Start from the training medians, then put in the user's choice
row = {**nums["defaults"], "pick": pick, "round": draft_round(pick)}
X = pd.DataFrame([row])[nums["columns"]]

pred = model.predict(X)[0]
lo, hi = max(pred + nums["err_lo"], 0), pred + nums["err_hi"]   # points per game can't go below 0
rnd = str(int(row["round"]))
p_role = nums["role_rate"][rnd]

c1, c2, c3 = st.columns(3)
c1.metric("Chance of a 6+ game season", f"{p_role:.0%}")
c2.metric("Peak PPG if he gets a role", f"{pred:,.1f}")
c3.metric("90% range if he gets a role", f"{lo:,.1f} to {hi:,.1f}")
st.metric("Expected peak PPG (chance × PPG if role)", f"{p_role * pred:,.1f}")
st.caption(f"The chance is the share of round-{rnd} RBs drafted 2015–2022 who had a 6+ game "
           f"season ({nums['role_n'][rnd]} players), so it is rough.")
st.caption(f"The interval is the middle 90% of the errors the model made on held-out players; on other "
           f"held-out players it covered {nums['measured_coverage']:.0%}. It shows typical error, not "
           "uncertainty in the model itself.")

# The prediction across draft pick, with the band
grid = np.arange(1, 261)
Xg = pd.DataFrame([{**row, "pick": p, "round": draft_round(p)} for p in grid])[nums["columns"]]
pg = model.predict(Xg)
fig, ax = plt.subplots(figsize=(7, 4))
ax.fill_between(grid, np.maximum(pg + nums["err_lo"], 0), pg + nums["err_hi"], alpha=0.2)
ev = np.array([nums["role_rate"][str(draft_round(p))] for p in grid]) * pg
ax.plot(grid, pg, label="If he gets a role")
ax.plot(grid, ev, ls=":", label="Expected (chance × PPG)")
ax.legend()
ax.axvline(pick, ls="--", color="red")
ax.set_xlabel("Draft pick (overall)")
ax.set_ylabel("Predicted peak PPR points per game")
st.pyplot(fig)
