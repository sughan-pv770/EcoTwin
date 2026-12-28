# Technical Project Report: EcoTwin — Reinforcement Learning for Urban Carbon Dispersal

**Organization:** Infotact Solutions  
**Intern:** Sughan Pv (Data Associate L1. Intern)  
**Domain:** Data Science & Machine Learning  
**Ref. No.:** ITS/DSML/2004  

---

## 1. Executive Summary
Urban air pollution and localized carbon ($\text{CO}_2$) hotspots pose severe public health and climate challenges. Static traffic and environmental policies fail to adapt to dynamic meteorological shifts (wind speed/direction) and diurnal rush-hour surges. **EcoTwin** addresses this by coupling a physics-inspired **2D Advection-Diffusion Urban Digital Twin** with a **Proximal Policy Optimization (PPO)** Reinforcement Learning agent. Across 15 evaluation episodes, the EcoTwin PPO agent achieved the highest mean episode reward (`-287.12` vs. `-824.62` for No Intervention and `-317.20` for Rule-Based Heuristic) and reduced peak $\text{CO}_2$ hotspots from `713.81 ppm` to `560.65 ppm`.

## 2. Dataset & Exploratory Data Analysis (EDA)
A 1-year hourly dataset (`35,040` records) was generated across four urban zones: `Commercial_CBD`, `Industrial`, `Residential`, and `Green_Park`.
- **Mean $\text{CO}_2$:** `452.08 ppm` (Peak: `700.32 ppm`)
- **Mean $\text{PM}_{2.5}$:** `30.66 µg/m³`
- **Key Findings:**
  - `Industrial` (`502.64 ppm`) and `Commercial_CBD` (`464.21 ppm`) exhibit the highest baseline concentrations.
  - Strong negative correlation between `wind_speed_ms` and `co2_ppm` confirms atmospheric dispersion dynamics.
  - Diurnal bimodal peaks align with morning (08:30) and evening (18:00) rush hours.

## 3. Digital Twin Environment (`EcoTwinEnv`)
Built on `gymnasium.Env` as a $10 \times 10$ spatial grid:
- **Physics:** 2D Laplacian diffusion + wind-vector advection + zone-specific emission & absorption rates.
- **Observation Space (106-dim):** Normalized $10 \times 10$ $\text{CO}_2$ grid + wind speed, wind direction ($\sin, \cos$), time of day ($\sin, \cos$), and traffic load.
- **Action Space (`MultiDiscrete([3, 3, 2])`):**
  1. *Traffic Control:* Normal, Eco-Routing, Strict Low-Emission Zone (LEZ).
  2. *Air Filtration:* Off, Eco-Mode, Max-Purge.
  3. *Green Corridor Boost:* Off, Active.
- **Reward Function:** Balances minimizing mean & peak $\text{CO}_2$ against traffic delay penalties and filtration energy costs.

## 4. Model Training & Evaluation Results
The PPO agent (`MlpPolicy`, `lr=3e-4`, `gamma=0.99`) was trained for `40,000` timesteps and benchmarked over 15 episodes:

| Policy | Mean Reward | Avg Mean $\text{CO}_2$ (ppm) | Avg Peak $\text{CO}_2$ (ppm) |
| :--- | :---: | :---: | :---: |
| **No Intervention** | -824.62 | 540.04 | 713.81 |
| **Rule-Based Heuristic** | -317.20 | **456.20** | 561.19 |
| **EcoTwin PPO (RL)** | **-287.12** | 462.47 | **560.65** |

## 5. Conclusion & Future Work
EcoTwin demonstrates that Reinforcement Learning can effectively manage urban carbon dispersal while avoiding unnecessary traffic delays and energy waste. Future extensions include multi-agent intersection control, real-time IoT sensor ingestion, and integration with OpenStreetMap road networks.
