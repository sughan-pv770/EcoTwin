"""
Urban Emissions & Meteorology Dataset Generator for EcoTwin.

Generates a realistic 1-year hourly dataset (8,760 hours) across 4 urban zone types
(Commercial/CBD, Industrial, Residential, Green Park) with traffic volume,
meteorological conditions (wind speed, wind direction, temperature, humidity),
and resulting CO2 (ppm) & PM2.5 (ug/m3) concentrations.
"""

import os
import numpy as np
import pandas as pd


def generate_urban_dataset(
    output_path: str = "data/urban_emissions_data.csv",
    seed: int = 42,
    n_days: int = 365,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_hours = n_days * 24
    timestamps = pd.date_range(start="2026-01-01 00:00:00", periods=n_hours, freq="h")

    zones = ["Commercial_CBD", "Industrial", "Residential", "Green_Park"]
    zone_emission_factor = {
        "Commercial_CBD": 1.35,
        "Industrial": 1.60,
        "Residential": 0.85,
        "Green_Park": 0.25,
    }
    zone_absorption = {
        "Commercial_CBD": 0.05,
        "Industrial": 0.03,
        "Residential": 0.10,
        "Green_Park": 0.45,
    }

    records = []
    for hour_idx, ts in enumerate(timestamps):
        hour = ts.hour
        day_of_week = ts.dayofweek
        is_weekend = 1 if day_of_week >= 5 else 0
        day_of_year = ts.dayofyear

        # Diurnal & seasonal meteorology
        temp_c = (
            24.0
            + 6.0 * np.sin(2 * np.pi * (day_of_year - 80) / 365.0)
            + 4.5 * np.sin(2 * np.pi * (hour - 9) / 24.0)
            + rng.normal(0, 1.2)
        )
        humidity_pct = np.clip(
            65.0 - 15.0 * np.sin(2 * np.pi * (hour - 9) / 24.0) + rng.normal(0, 5.0),
            25.0,
            95.0,
        )
        wind_speed_ms = np.clip(
            3.2 + 1.5 * np.sin(2 * np.pi * (hour - 12) / 24.0) + rng.exponential(1.0),
            0.3,
            14.0,
        )
        wind_dir_deg = (180.0 + 60.0 * np.sin(2 * np.pi * hour_idx / 168.0) + rng.normal(0, 25.0)) % 360.0

        # Rush-hour traffic multiplier
        morning_peak = np.exp(-0.5 * ((hour - 8.5) / 1.5) ** 2)
        evening_peak = np.exp(-0.5 * ((hour - 18.0) / 1.8) ** 2)
        weekend_scale = 0.70 if is_weekend else 1.0
        base_traffic = (0.25 + 0.75 * (morning_peak + evening_peak)) * weekend_scale

        for zone in zones:
            z_factor = zone_emission_factor[zone]
            z_absorb = zone_absorption[zone]

            traffic_volume = int(
                np.clip(base_traffic * z_factor * 1200 + rng.normal(0, 60), 40, 3500)
            )
            heavy_vehicle_pct = np.clip(
                (0.28 if zone == "Industrial" else 0.10) + rng.normal(0, 0.03),
                0.02,
                0.45,
            )

            # Dispersion reduces concentration when wind is strong
            dispersion_coef = 1.0 / (1.0 + 0.22 * wind_speed_ms)
            emission_rate = (traffic_volume / 1000.0) * (1.0 + 1.2 * heavy_vehicle_pct) * z_factor

            co2_ppm = np.clip(
                410.0
                + 95.0 * emission_rate * dispersion_coef * (1.0 - z_absorb)
                + rng.normal(0, 8.0),
                395.0,
                950.0,
            )
            pm25_ugm3 = np.clip(
                12.0
                + 42.0 * emission_rate * dispersion_coef * (1.0 - z_absorb)
                + rng.normal(0, 3.5),
                5.0,
                220.0,
            )

            records.append(
                {
                    "timestamp": ts,
                    "hour": hour,
                    "day_of_week": day_of_week,
                    "is_weekend": is_weekend,
                    "zone": zone,
                    "traffic_volume": traffic_volume,
                    "heavy_vehicle_pct": round(float(heavy_vehicle_pct), 4),
                    "wind_speed_ms": round(float(wind_speed_ms), 2),
                    "wind_dir_deg": round(float(wind_dir_deg), 1),
                    "temperature_c": round(float(temp_c), 2),
                    "humidity_pct": round(float(humidity_pct), 1),
                    "co2_ppm": round(float(co2_ppm), 2),
                    "pm25_ugm3": round(float(pm25_ugm3), 2),
                }
            )

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    df = generate_urban_dataset()
    print(f"Generated dataset with shape: {df.shape}")
    print(df.head())
