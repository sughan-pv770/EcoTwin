"""
Exploratory Data Analysis (EDA) for EcoTwin Urban Emissions Dataset.

Generates summary statistics and 4 publication-ready visualizations:
1. Diurnal CO2 & Traffic patterns by urban zone
2. Wind speed vs. CO2 concentration (dispersion effect)
3. Correlation heatmap of meteorological, traffic, and pollution features
4. Zone-wise CO2 & PM2.5 distribution boxplots
"""

import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def run_eda(
    data_path: str = "data/urban_emissions_data.csv",
    output_dir: str = "outputs/eda",
) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(data_path, parse_dates=["timestamp"])

    sns.set_theme(style="whitegrid", palette="viridis")

    # 1. Diurnal CO2 & Traffic Pattern
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    hourly_co2 = df.groupby(["hour", "zone"])["co2_ppm"].mean().reset_index()
    sns.lineplot(data=hourly_co2, x="hour", y="co2_ppm", hue="zone", marker="o", ax=axes[0])
    axes[0].set_title("Average Diurnal CO2 Concentration by Zone", fontweight="bold")
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel("CO2 (ppm)")
    axes[0].set_xticks(range(0, 24, 3))

    hourly_traffic = df.groupby(["hour", "zone"])["traffic_volume"].mean().reset_index()
    sns.lineplot(data=hourly_traffic, x="hour", y="traffic_volume", hue="zone", marker="s", ax=axes[1])
    axes[1].set_title("Average Diurnal Traffic Volume by Zone", fontweight="bold")
    axes[1].set_xlabel("Hour of Day")
    axes[1].set_ylabel("Traffic Volume (vehicles/hr)")
    axes[1].set_xticks(range(0, 24, 3))

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "01_diurnal_patterns.png"), dpi=200)
    plt.close()

    # 2. Wind Speed vs. CO2 Concentration
    sample_df = df.sample(min(3000, len(df)), random_state=42)
    plt.figure(figsize=(9, 5))
    sns.scatterplot(
        data=sample_df,
        x="wind_speed_ms",
        y="co2_ppm",
        hue="zone",
        alpha=0.5,
        s=25,
    )
    plt.title("Wind Speed vs. CO2 Concentration (Dispersion Effect)", fontweight="bold")
    plt.xlabel("Wind Speed (m/s)")
    plt.ylabel("CO2 (ppm)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "02_wind_dispersion.png"), dpi=200)
    plt.close()

    # 3. Correlation Heatmap
    num_cols = [
        "traffic_volume",
        "heavy_vehicle_pct",
        "wind_speed_ms",
        "temperature_c",
        "humidity_pct",
        "co2_ppm",
        "pm25_ugm3",
    ]
    corr = df[num_cols].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
    plt.title("Feature Correlation Matrix", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "03_correlation_heatmap.png"), dpi=200)
    plt.close()

    # 4. Zone-wise Distributions
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=df, x="zone", y="co2_ppm", ax=axes[0])
    axes[0].set_title("CO2 Distribution by Urban Zone", fontweight="bold")
    axes[0].tick_params(axis="x", rotation=15)

    sns.boxplot(data=df, x="zone", y="pm25_ugm3", ax=axes[1])
    axes[1].set_title("PM2.5 Distribution by Urban Zone", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "04_zone_distributions.png"), dpi=200)
    plt.close()

    summary = {
        "total_records": int(len(df)),
        "zones": df["zone"].unique().tolist(),
        "co2_mean_ppm": round(float(df["co2_ppm"].mean()), 2),
        "co2_max_ppm": round(float(df["co2_ppm"].max()), 2),
        "pm25_mean_ugm3": round(float(df["pm25_ugm3"].mean()), 2),
        "zone_means": df.groupby("zone")[["co2_ppm", "pm25_ugm3", "traffic_volume"]]
        .mean()
        .round(2)
        .to_dict(orient="index"),
    }
    with open(os.path.join(output_dir, "eda_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    stats = run_eda()
    print("EDA complete. Summary:")
    print(json.dumps(stats, indent=2))
