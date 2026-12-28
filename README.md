# 🌍 EcoTwin: Reinforcement Learning for Urban Carbon Dispersal

**Infotact Solutions — Data Science & Machine Learning Internship Project**  
**Intern:** Sughan Pv | **Ref. No.:** ITS/DSML/2004

---

## 📌 Project Overview
**EcoTwin** is an AI-powered **Urban Digital Twin** that simulates how carbon ($\text{CO}_2$ / $\text{PM}_{2.5}$) builds up and disperses across a 2D city grid under varying traffic and meteorological conditions, and uses **Reinforcement Learning (PPO)** to dynamically control urban interventions (traffic eco-routing/LEZ, smart air-filtration, and green corridors) to minimize pollution hotspots while preserving traffic efficiency.

---

## 🏗️ Project Structure
```text
ecotwin/
├── app.py                          # Interactive Streamlit Demo Dashboard
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── data/
│   └── urban_emissions_data.csv    # 35,040-row hourly urban emissions & weather dataset
├── docs/
│   └── Project_Report.md           # Comprehensive technical project report
├── deliverables/
│   └── EcoTwin_Presentation.pptx   # Final internship presentation deck
├── models/
│   └── ppo_ecotwin.zip             # Trained PPO Reinforcement Learning agent
├── outputs/
│   ├── eda/                        # EDA summary JSON & 4 publication-ready plots
│   └── eval/                       # Evaluation metrics JSON & comparison bar charts
├── src/
│   ├── data_generator.py           # Synthetic/calibrated urban dataset generator
│   ├── eda.py                      # Exploratory Data Analysis pipeline
│   ├── train.py                    # PPO training & baseline evaluation pipeline
│   ├── generate_ppt.py             # Automated PowerPoint deck generator
│   └── env/
│       └── ecotwin_env.py          # Custom Gymnasium 2D Advection-Diffusion Digital Twin
└── tests/
    └── test_env.py                 # Unit tests for EcoTwinEnv
```

---

## 🚀 Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate dataset & run EDA:**
   ```bash
   python -m src.data_generator
   python -m src.eda
   ```

3. **Run unit tests:**
   ```bash
   python -m pytest tests/test_env.py -v
   ```

4. **Train PPO agent & evaluate baselines:**
   ```bash
   python -m src.train
   ```

5. **Launch the Interactive Demo Dashboard:**
   ```bash
   streamlit run app.py
   ```
