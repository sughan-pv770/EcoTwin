"""
Generate the final EcoTwin Internship Presentation (PPTX).
"""

import os
from pptx import Presentation
from pptx.util import Inches, Pt


def build_presentation(output_path: str = "deliverables/EcoTwin_Presentation.pptx"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Slide 1: Title Slide
    slide1 = prs.slides.add_slide(prs.slide_layouts[0])
    slide1.shapes.title.text = "EcoTwin: Reinforcement Learning for Urban Carbon Dispersal"
    slide1.placeholders[1].text = (
        "Infotact Solutions — Data Science & Machine Learning Internship\n"
        "Intern: Sughan Pv | Ref. No.: ITS/DSML/2004"
    )

    # Slide 2: Problem Statement & Objective
    slide2 = prs.slides.add_slide(prs.slide_layouts[1])
    slide2.shapes.title.text = "1. Problem Statement & Objective"
    tf2 = slide2.placeholders[1].text_frame
    tf2.text = "Urban carbon hotspots fluctuate rapidly due to rush-hour traffic and shifting wind patterns."
    for bullet in [
        "Static traffic & environmental rules fail to adapt in real time.",
        "Objective: Build a physics-based Urban Digital Twin (EcoTwinEnv).",
        "Train a PPO Reinforcement Learning agent to dynamically balance CO2 reduction, traffic flow, and energy cost.",
    ]:
        p = tf2.add_paragraph()
        p.text = bullet
        p.level = 1

    # Slide 3: Dataset & EDA
    slide3 = prs.slides.add_slide(prs.slide_layouts[5])
    slide3.shapes.title.text = "2. Exploratory Data Analysis (35,040 Hourly Records)"
    if os.path.exists("outputs/eda/01_diurnal_patterns.png"):
        slide3.shapes.add_picture(
            "outputs/eda/01_diurnal_patterns.png", Inches(0.5), Inches(1.5), width=Inches(6.0)
        )
    if os.path.exists("outputs/eda/03_correlation_heatmap.png"):
        slide3.shapes.add_picture(
            "outputs/eda/03_correlation_heatmap.png", Inches(6.8), Inches(1.5), width=Inches(5.8)
        )

    # Slide 4: Digital Twin Architecture
    slide4 = prs.slides.add_slide(prs.slide_layouts[1])
    slide4.shapes.title.text = "3. EcoTwin Digital Twin Architecture"
    tf4 = slide4.placeholders[1].text_frame
    tf4.text = "Custom Gymnasium Environment (10x10 Urban Grid)"
    for bullet in [
        "Zones: Commercial/CBD, Industrial, Residential, and Green Parks.",
        "Physics: 2D Advection-Diffusion model driven by wind speed & direction.",
        "Observation Space (106-dim): Normalized CO2 grid + meteorology + traffic load.",
        "Action Space: Traffic Eco-Routing/LEZ, Smart Air Filtration, Green Corridors.",
    ]:
        p = tf4.add_paragraph()
        p.text = bullet
        p.level = 1

    # Slide 5: Model Evaluation Results
    slide5 = prs.slides.add_slide(prs.slide_layouts[5])
    slide5.shapes.title.text = "4. Model Evaluation: PPO vs. Baselines (15 Episodes)"
    if os.path.exists("outputs/eval/evaluation_comparison.png"):
        slide5.shapes.add_picture(
            "outputs/eval/evaluation_comparison.png", Inches(0.6), Inches(1.6), width=Inches(12.0)
        )

    # Slide 6: Conclusion & Live Demo
    slide6 = prs.slides.add_slide(prs.slide_layouts[1])
    slide6.shapes.title.text = "5. Conclusion & Live Demonstration"
    tf6 = slide6.placeholders[1].text_frame
    tf6.text = "EcoTwin PPO achieved the highest reward (-287.12) and lowest peak CO2 (560.65 ppm)."
    for bullet in [
        "65% improvement in episode reward over No Intervention (-824.62).",
        "Interactive Streamlit Dashboard (app.py) enables real-time scenario testing.",
        "Ready for deployment and future multi-agent / IoT sensor integration.",
    ]:
        p = tf6.add_paragraph()
        p.text = bullet
        p.level = 1

    prs.save(output_path)
    print(f"Presentation saved to {output_path}")


if __name__ == "__main__":
    build_presentation()
