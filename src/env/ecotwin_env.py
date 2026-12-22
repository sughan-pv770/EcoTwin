"""
EcoTwin: 2D Urban Carbon Dispersal Digital Twin (Gymnasium Environment).

Simulates a 10x10 urban city grid with:
- Zone types: Residential (0), Commercial/CBD (1), Industrial (2), Green Park (3)
- 2D Advection-Diffusion physics driven by wind speed & direction
- Diurnal traffic emission cycles
- RL-controlled urban interventions (Traffic Rerouting/LEZ, Air Filtration, Green Corridors)
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class EcoTwinEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(
        self,
        grid_size: int = 10,
        max_steps: int = 48,
        seed: int | None = None,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)

        # Action space:
        # [0] Traffic Control: 0=Normal, 1=Eco-Routing, 2=Strict Low-Emission Zone
        # [1] Air Filtration: 0=Off, 1=Eco-Mode, 2=Max-Purge
        # [2] Green Corridor: 0=Off, 1=Active
        self.action_space = spaces.MultiDiscrete([3, 3, 2])

        # Observation: flattened 10x10 CO2 grid (100) + wind_speed, sin(dir), cos(dir), sin(hr), cos(hr), traffic (6)
        obs_dim = grid_size * grid_size + 6
        self.observation_space = spaces.Box(
            low=-1.0, high=2.0, shape=(obs_dim,), dtype=np.float32
        )

        self.zone_map = self._build_city_layout()
        self.co2_grid = np.zeros((grid_size, grid_size), dtype=np.float32)
        self.step_count = 0
        self.hour = 6.0
        self.wind_speed = 3.0
        self.wind_dir = 0.0
        self.traffic_load = 0.5

    def _build_city_layout(self) -> np.ndarray:
        """Create a deterministic 10x10 city layout with CBD, Industrial, Residential, and Parks."""
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        # Commercial / CBD in the center
        grid[3:7, 3:7] = 1
        # Industrial in top-left / outer edge
        grid[0:3, 0:3] = 2
        grid[7:10, 0:2] = 2
        # Green Parks
        grid[1:3, 7:9] = 3
        grid[7:9, 7:9] = 3
        grid[4:6, 1:2] = 3
        return grid

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.hour = float(self.rng.integers(0, 24))
        self.wind_speed = float(self.rng.uniform(1.0, 6.0))
        self.wind_dir = float(self.rng.uniform(0.0, 2 * np.pi))

        # Baseline ambient CO2 ~ 415 ppm
        self.co2_grid = np.full(
            (self.grid_size, self.grid_size), 415.0, dtype=np.float32
        ) + self.rng.normal(0, 5.0, size=(self.grid_size, self.grid_size)).astype(np.float32)

        self._update_traffic_load()
        return self._get_obs(), self._get_info()

    def _update_traffic_load(self):
        morning = np.exp(-0.5 * ((self.hour - 8.5) / 1.8) ** 2)
        evening = np.exp(-0.5 * ((self.hour - 18.0) / 2.0) ** 2)
        self.traffic_load = float(np.clip(0.25 + 0.75 * (morning + evening), 0.15, 1.0))

    def step(self, action):
        traffic_ctrl, filtration, green_corridor = int(action[0]), int(action[1]), int(action[2])

        # 1. Emissions injection based on zone & traffic control
        emission_grid = np.zeros_like(self.co2_grid)
        traffic_mult = {0: 1.0, 1: 0.78, 2: 0.55}[traffic_ctrl]

        for r in range(self.grid_size):
            for c in range(self.grid_size):
                z = self.zone_map[r, c]
                if z == 0:  # Residential
                    emission_grid[r, c] = 18.0 * self.traffic_load * traffic_mult
                elif z == 1:  # Commercial/CBD
                    emission_grid[r, c] = 42.0 * self.traffic_load * traffic_mult
                elif z == 2:  # Industrial
                    emission_grid[r, c] = 52.0 * (0.7 + 0.3 * self.traffic_load)
                elif z == 3:  # Green Park
                    emission_grid[r, c] = 4.0 * self.traffic_load

        # 2. Advection-Diffusion Physics
        u = self.wind_speed * np.cos(self.wind_dir) * 0.08
        v = self.wind_speed * np.sin(self.wind_dir) * 0.08

        new_grid = self.co2_grid.copy() + emission_grid
        # Diffusion (4-neighbor Laplacian)
        padded = np.pad(new_grid, 1, mode="edge")
        laplacian = (
            padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
            - 4 * new_grid
        )
        new_grid += 0.15 * laplacian

        # Wind advection (upwind shift blend)
        shift_r = int(np.sign(u))
        shift_c = int(np.sign(v))
        advected = np.roll(new_grid, shift=(shift_r, shift_c), axis=(0, 1))
        advect_weight = float(np.clip(abs(u) + abs(v), 0.0, 0.35))
        new_grid = (1.0 - advect_weight) * new_grid + advect_weight * advected

        # 3. Natural decay, Park absorption, Filtration & Green Corridor
        decay = np.full_like(new_grid, 0.08)
        decay[self.zone_map == 3] += 0.14  # Parks absorb more CO2
        if green_corridor == 1:
            decay[self.zone_map == 1] += 0.06  # Green corridor boosts CBD absorption
        if filtration == 1:
            decay += 0.05
        elif filtration == 2:
            decay += 0.11

        # Pull toward ambient 405 ppm
        new_grid = 405.0 + (new_grid - 405.0) * (1.0 - np.clip(decay, 0.0, 0.45))
        self.co2_grid = np.clip(new_grid, 390.0, 1200.0).astype(np.float32)

        # 4. Advance time & weather
        self.step_count += 1
        self.hour = (self.hour + 1.0) % 24.0
        self.wind_speed = float(np.clip(self.wind_speed + self.rng.normal(0, 0.3), 0.4, 10.0))
        self.wind_dir = float((self.wind_dir + self.rng.normal(0, 0.15)) % (2 * np.pi))
        self._update_traffic_load()

        # 5. Reward: minimize mean & peak CO2, penalize traffic delay & energy cost
        mean_co2 = float(np.mean(self.co2_grid))
        max_co2 = float(np.max(self.co2_grid))
        co2_penalty = (mean_co2 - 410.0) * 0.05 + max(0.0, max_co2 - 520.0) * 0.08

        traffic_delay_cost = {0: 0.0, 1: 0.6, 2: 1.8}[traffic_ctrl] * self.traffic_load
        energy_cost = {0: 0.0, 1: 0.5, 2: 1.4}[filtration] + (0.4 if green_corridor else 0.0)

        reward = -(co2_penalty + traffic_delay_cost + energy_cost)
        terminated = False
        truncated = self.step_count >= self.max_steps

        return self._get_obs(), float(reward), terminated, truncated, self._get_info()

    def _get_obs(self) -> np.ndarray:
        norm_grid = (self.co2_grid.flatten() - 400.0) / 400.0
        meta = np.array(
            [
                self.wind_speed / 10.0,
                np.sin(self.wind_dir),
                np.cos(self.wind_dir),
                np.sin(2 * np.pi * self.hour / 24.0),
                np.cos(2 * np.pi * self.hour / 24.0),
                self.traffic_load,
            ],
            dtype=np.float32,
        )
        return np.concatenate([norm_grid, meta]).astype(np.float32)

    def _get_info(self) -> dict:
        return {
            "mean_co2": round(float(np.mean(self.co2_grid)), 2),
            "max_co2": round(float(np.max(self.co2_grid)), 2),
            "hour": self.hour,
            "wind_speed": round(self.wind_speed, 2),
            "traffic_load": round(self.traffic_load, 2),
        }
