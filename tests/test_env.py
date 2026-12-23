"""Unit tests for EcoTwinEnv."""
import numpy as np
from src.env.ecotwin_env import EcoTwinEnv


def test_env_reset_and_step():
    env = EcoTwinEnv(grid_size=10, max_steps=24, seed=42)
    obs, info = env.reset()
    assert obs.shape == (106,)
    assert "mean_co2" in info
    assert "max_co2" in info

    for _ in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (106,)
        assert isinstance(reward, float)
        assert not terminated
        assert not truncated


def test_env_truncation():
    env = EcoTwinEnv(grid_size=10, max_steps=10, seed=123)
    env.reset()
    truncated = False
    for _ in range(10):
        _, _, _, truncated, _ = env.step([0, 0, 0])
    assert truncated is True


def test_intervention_reduces_co2():
    env_no_ctrl = EcoTwinEnv(grid_size=10, max_steps=24, seed=7)
    env_max_ctrl = EcoTwinEnv(grid_size=10, max_steps=24, seed=7)
    env_no_ctrl.reset()
    env_max_ctrl.reset()

    for _ in range(12):
        _, _, _, _, info_no = env_no_ctrl.step([0, 0, 0])
        _, _, _, _, info_max = env_max_ctrl.step([2, 2, 1])

    assert info_max["mean_co2"] < info_no["mean_co2"]
