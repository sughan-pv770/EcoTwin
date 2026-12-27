"""
EcoTwin: Interactive Urban Carbon Dispersal Digital Twin & RL Dashboard.

Run with:
    streamlit run app.py
"""

import os
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from stable_baselines3 import PPO

from src.env.ecotwin_env import EcoTwinEnv
from src.train import rule_based_policy

st.set_page_config(
    page_title="EcoTwin | RL Urban Carbon Dispersal",
    page_icon="🌍",
    layout="wide",
)

st.title("🌍 EcoTwin: Reinforcement Learning for Urban Carbon Dispersal")
st.caption("Infotact Solutions — Data Science & Machine Learning Internship Project")

tab_sim, tab_eda, tab_eval = st.tabs(
    ["🏙️ Live Digital Twin Simulation", "📊 Exploratory Data Analysis", "🏆 Model Evaluation"]
)

# ---------------------------------------------------------------------------
# TAB 1: Live Digital Twin Simulation
# ---------------------------------------------------------------------------
with tab_sim:
    col_ctrl, col_viz = st.columns([1, 2.5])

    with col_ctrl:
        st.subheader("Simulation Controls")
        policy_choice = st.selectbox(
            "Control Policy",
            ["EcoTwin PPO (RL)", "Rule-Based Heuristic", "No Intervention"],
        )
        n_steps = st.slider("Simulation Hours", min_value=12, max_value=48, value=24, step=6)
        init_wind_speed = st.slider("Initial Wind Speed (m/s)", 0.5, 10.0, 3.5, 0.5)
        init_wind_dir_deg = st.slider("Initial Wind Direction (°)", 0, 360, 90, 15)
        seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42)
        run_btn = st.button("▶ Run Simulation", type="primary", use_container_width=True)

        st.markdown("---")
        st.markdown("**City Zone Legend:**")
        st.markdown("- 🏢 **Center (3:7, 3:7):** Commercial / CBD\n- 🏭 **Outer Edges:** Industrial\n- 🌳 **Parks:** Green Carbon Sinks\n- 🏠 **Remaining:** Residential")

    with col_viz:
        if run_btn or "sim_history" not in st.session_state:
            env = EcoTwinEnv(grid_size=10, max_steps=n_steps, seed=int(seed))
            obs, _ = env.reset()
            env.wind_speed = float(init_wind_speed)
            env.wind_dir = float(np.deg2rad(init_wind_dir_deg))

            model = None
            if policy_choice == "EcoTwin PPO (RL)" and os.path.exists("models/ppo_ecotwin.zip"):
                model = PPO.load("models/ppo_ecotwin.zip")

            history = []
            total_reward = 0.0
            for step in range(n_steps):
                if policy_choice == "EcoTwin PPO (RL)" and model is not None:
                    action, _ = model.predict(obs, deterministic=True)
                elif policy_choice == "Rule-Based Heuristic":
                    action = rule_based_policy(env)
                else:
                    action = [0, 0, 0]

                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                history.append(
                    {
                        "step": step + 1,
                        "hour": int(info["hour"]),
                        "mean_co2": info["mean_co2"],
                        "max_co2": info["max_co2"],
                        "reward": round(reward, 2),
                        "grid": env.co2_grid.copy(),
                        "action": [int(a) for a in action],
                    }
                )
                if terminated or truncated:
                    break

            st.session_state["sim_history"] = history
            st.session_state["total_reward"] = round(total_reward, 2)
            st.session_state["policy_used"] = policy_choice

        history = st.session_state["sim_history"]
        final = history[-1]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final Mean CO₂", f"{final['mean_co2']} ppm")
        m2.metric("Final Peak CO₂", f"{final['max_co2']} ppm")
        m3.metric("Total Episode Reward", f"{st.session_state['total_reward']}")
        m4.metric("Policy", st.session_state["policy_used"])

        hour_idx = st.slider(
            "Inspect Simulation Hour",
            min_value=1,
            max_value=len(history),
            value=len(history),
        )
        frame = history[hour_idx - 1]
        fig_heat = px.imshow(
            frame["grid"],
            color_continuous_scale="RdYlGn_r",
            zmin=400,
            zmax=650,
            labels={"color": "CO₂ (ppm)"},
            title=f"City CO₂ Concentration Grid — Step {frame['step']} (Hour {frame['hour']:02d}:00) | Action: {frame['action']}",
        )
        fig_heat.update_layout(height=420)
        st.plotly_chart(fig_heat, use_container_width=True)

        df_hist = pd.DataFrame(
            [
                {"Step": h["step"], "Mean CO2 (ppm)": h["mean_co2"], "Peak CO2 (ppm)": h["max_co2"]}
                for h in history
            ]
        )
        fig_line = px.line(
            df_hist,
            x="Step",
            y=["Mean CO2 (ppm)", "Peak CO2 (ppm)"],
            title="CO₂ Concentration Trajectory",
        )
        st.plotly_chart(fig_line, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 2: Exploratory Data Analysis
# ---------------------------------------------------------------------------
with tab_eda:
    st.subheader("Urban Emissions & Meteorology Dataset (35,040 Hourly Records)")
    if os.path.exists("outputs/eda/eda_summary.json"):
        with open("outputs/eda/eda_summary.json") as f:
            eda_stats = json.load(f)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Records", f"{eda_stats['total_records']:,}")
        c2.metric("Mean CO₂", f"{eda_stats['co2_mean_ppm']} ppm")
        c3.metric("Max CO₂", f"{eda_stats['co2_max_ppm']} ppm")
        c4.metric("Mean PM2.5", f"{eda_stats['pm25_mean_ugm3']} µg/m³")

    eda_imgs = [
        ("outputs/eda/01_diurnal_patterns.png", "Diurnal CO₂ & Traffic Patterns"),
        ("outputs/eda/02_wind_dispersion.png", "Wind Speed vs. CO₂ Dispersion"),
        ("outputs/eda/03_correlation_heatmap.png", "Feature Correlation Matrix"),
        ("outputs/eda/04_zone_distributions.png", "Zone-wise Pollution Distributions"),
    ]
    for i in range(0, len(eda_imgs), 2):
        cols = st.columns(2)
        for j in range(2):
            path, caption = eda_imgs[i + j]
            if os.path.exists(path):
                cols[j].image(path, caption=caption, use_column_width=True)

# ---------------------------------------------------------------------------
# TAB 3: Model Evaluation
# ---------------------------------------------------------------------------
with tab_eval:
    st.subheader("RL Agent vs. Baseline Benchmarks (15 Evaluation Episodes)")
    if os.path.exists("outputs/eval/evaluation_results.json"):
        with open("outputs/eval/evaluation_results.json") as f:
            eval_res = json.load(f)
        st.dataframe(pd.DataFrame(eval_res), use_container_width=True)
    if os.path.exists("outputs/eval/evaluation_comparison.png"):
        st.image("outputs/eval/evaluation_comparison.png", use_column_width=True)
