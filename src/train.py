"""
EcoTwin RL Training & Baseline Evaluation Pipeline.

Trains a PPO (Proximal Policy Optimization) agent on EcoTwinEnv,
evaluates it against No-Intervention and Rule-Based Heuristic baselines,
and saves the trained model, evaluation metrics, and comparison plots.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from src.env.ecotwin_env import EcoTwinEnv


def rule_based_policy(env: EcoTwinEnv) -> list[int]:
    """Static threshold heuristic for urban carbon control."""
    mean_co2 = float(np.mean(env.co2_grid))
    max_co2 = float(np.max(env.co2_grid))
    if max_co2 > 540 or mean_co2 > 490:
        return [2, 2, 1]
    elif max_co2 > 480 or mean_co2 > 450:
        return [1, 1, 1]
    return [0, 0, 0]


def evaluate_policy(policy_fn, name: str, n_episodes: int = 15) -> dict:
    rewards, mean_co2s, max_co2s = [], [], []
    for ep in range(n_episodes):
        env = EcoTwinEnv(grid_size=10, max_steps=48, seed=100 + ep)
        obs, _ = env.reset()
        ep_reward = 0.0
        ep_means, ep_maxs = [], []
        done = False
        while not done:
            action = policy_fn(env, obs)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_means.append(info["mean_co2"])
            ep_maxs.append(info["max_co2"])
            done = terminated or truncated
        rewards.append(ep_reward)
        mean_co2s.append(float(np.mean(ep_means)))
        max_co2s.append(float(np.max(ep_maxs)))

    return {
        "policy": name,
        "mean_reward": round(float(np.mean(rewards)), 2),
        "std_reward": round(float(np.std(rewards)), 2),
        "avg_mean_co2_ppm": round(float(np.mean(mean_co2s)), 2),
        "avg_peak_co2_ppm": round(float(np.mean(max_co2s)), 2),
    }


def train_and_evaluate(total_timesteps: int = 40000):
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs/eval", exist_ok=True)

    env = Monitor(EcoTwinEnv(grid_size=10, max_steps=48, seed=42))
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=1,
        seed=42,
    )
    print(f"Training PPO agent for {total_timesteps} timesteps...")
    model.learn(total_timesteps=total_timesteps)
    model_path = "models/ppo_ecotwin.zip"
    model.save(model_path)
    print(f"Saved trained model to {model_path}")

    # Evaluate all 3 policies
    res_no_ctrl = evaluate_policy(lambda e, o: [0, 0, 0], "No Intervention")
    res_rule = evaluate_policy(lambda e, o: rule_based_policy(e), "Rule-Based Heuristic")
    res_ppo = evaluate_policy(
        lambda e, o: model.predict(o, deterministic=True)[0], "EcoTwin PPO (RL)"
    )

    results = [res_no_ctrl, res_rule, res_ppo]
    with open("outputs/eval/evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot comparison
    names = [r["policy"] for r in results]
    avg_co2 = [r["avg_mean_co2_ppm"] for r in results]
    peak_co2 = [r["avg_peak_co2_ppm"] for r in results]
    rewards = [r["mean_reward"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    colors = ["#d9534f", "#f0ad4e", "#2ca02c"]

    axes[0].bar(names, avg_co2, color=colors)
    axes[0].set_title("Average Mean CO2 (ppm) - Lower is Better", fontweight="bold")
    axes[0].set_ylabel("CO2 (ppm)")
    axes[0].tick_params(axis="x", rotation=12)

    axes[1].bar(names, peak_co2, color=colors)
    axes[1].set_title("Average Peak Hotspot CO2 (ppm) - Lower is Better", fontweight="bold")
    axes[1].set_ylabel("CO2 (ppm)")
    axes[1].tick_params(axis="x", rotation=12)

    axes[2].bar(names, rewards, color=colors)
    axes[2].set_title("Mean Episode Reward - Higher is Better", fontweight="bold")
    axes[2].set_ylabel("Total Reward")
    axes[2].tick_params(axis="x", rotation=12)

    plt.tight_layout()
    plt.savefig("outputs/eval/evaluation_comparison.png", dpi=200)
    plt.close()

    print("Evaluation Results:")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    train_and_evaluate()
