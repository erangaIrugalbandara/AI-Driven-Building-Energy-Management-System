"""
Building Thermal Environment Simulator
Simulates building temperature dynamics and energy consumption
"""

import numpy as np
from collections import deque
from typing import Dict, Tuple


class BuildingSimulator:
    """
    Simulates building thermal dynamics for testing control strategies
    """

    def __init__(self):
        # Building physical properties
        self.thermal_mass = 1000.0
        self.ua_value = 50.0

        # Comfort settings
        self.comfort_temp_min = 21.0
        self.comfort_temp_max = 24.0
        self.setpoint_nominal = 22.5

        # Temperature limits
        self.temp_min = 18.0
        self.temp_max = 28.0

        # State variables
        self.current_temp = 22.5
        self.outdoor_temp = 20.0
        self.hour = 9
        self.day = 0
        self.occupancy = 1

        # History tracking
        self.history = deque(maxlen=24)

        # Episode settings
        self.step_count = 0
        self.max_steps = 168  # 1 week

    def reset(self) -> np.ndarray:
        """Reset simulation to initial state"""
        self.current_temp = np.random.uniform(21, 24)
        self.outdoor_temp = np.random.uniform(15, 25)
        self.hour = np.random.randint(0, 24)
        self.day = 0
        self.step_count = 0

        # Initialize history
        self.history.clear()
        for _ in range(24):
            self.history.append({
                'temp': self.current_temp,
                'outdoor_temp': self.outdoor_temp,
                'energy': 50.0
            })

        return self._get_state()

    def _get_occupancy(self) -> float:
        """Determine occupancy based on time"""
        is_weekday = self.day % 7 < 5

        if is_weekday:
            if 8 <= self.hour < 18:
                return 1.0  # Fully occupied
            else:
                return 0.0  # Unoccupied
        else:
            if 10 <= self.hour < 16:
                return 0.3  # Partially occupied
            else:
                return 0.0

    def _get_state(self) -> np.ndarray:
        """Get current state vector"""
        self.occupancy = self._get_occupancy()

        state = np.array([
            self.current_temp,
            self.outdoor_temp,
            self.occupancy,
            np.sin(2 * np.pi * self.hour / 24),
            np.cos(2 * np.pi * self.hour / 24),
            np.sin(2 * np.pi * self.day / 7),
            np.cos(2 * np.pi * self.day / 7),
            self.comfort_temp_min,
            self.comfort_temp_max
        ])

        return state

    def _calculate_energy(self, setpoint: float) -> float:
        """Calculate energy consumption based on setpoint"""
        base_load = 20.0
        temp_diff = abs(setpoint - self.outdoor_temp)
        hvac_load = temp_diff * 2.5
        occupancy_load = self.occupancy * 15.0
        total_energy = base_load + hvac_load + occupancy_load

        return total_energy

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Take one simulation step

        Args:
            action: 0 (decrease), 1 (maintain), 2 (increase)

        Returns:
            next_state, reward, done, info
        """
        # Map action to setpoint adjustment
        action_map = {0: -1.0, 1: 0.0, 2: 1.0}
        setpoint_adjustment = action_map[action]

        # Calculate target setpoint
        target_setpoint = self.current_temp + setpoint_adjustment
        target_setpoint = np.clip(target_setpoint, self.temp_min, self.temp_max)

        # Calculate energy consumption
        energy = self._calculate_energy(target_setpoint)

        # Update temperature (thermal dynamics)
        outdoor_effect = (self.outdoor_temp - self.current_temp) * (self.ua_value / self.thermal_mass)
        hvac_effect = (target_setpoint - self.current_temp) * 0.5
        internal_gains = self.occupancy * 0.3

        self.current_temp += outdoor_effect + hvac_effect + internal_gains
        self.current_temp = np.clip(self.current_temp, self.temp_min, self.temp_max)

        # Update outdoor temperature (daily cycle)
        daily_variation = 5 * np.sin(2 * np.pi * self.hour / 24)
        self.outdoor_temp += np.random.normal(0, 0.5) + 0.1 * daily_variation
        self.outdoor_temp = np.clip(self.outdoor_temp, 10, 35)

        # Calculate reward
        reward = self._calculate_reward(energy, self.current_temp)

        # Update time
        self.hour += 1
        if self.hour >= 24:
            self.hour = 0
            self.day += 1

        self.step_count += 1
        done = self.step_count >= self.max_steps

        # Update history
        self.history.append({
            'temp': self.current_temp,
            'outdoor_temp': self.outdoor_temp,
            'energy': energy
        })

        # Get next state
        next_state = self._get_state()

        # Info dictionary
        info = {
            'energy': energy,
            'temp': self.current_temp,
            'outdoor_temp': self.outdoor_temp,
            'occupancy': self.occupancy,
            'hour': self.hour,
            'day': self.day,
            'action': action,
            'comfort_violation': self._check_comfort_violation()
        }

        return next_state, reward, done, info

    def _calculate_reward(self, energy: float, temp: float) -> float:
        """Calculate reward based on energy and comfort"""
        # Energy cost
        energy_cost = energy / 100.0

        # Comfort penalty
        if self.occupancy > 0:
            if temp < self.comfort_temp_min:
                comfort_penalty = 10.0 * (self.comfort_temp_min - temp) ** 2
            elif temp > self.comfort_temp_max:
                comfort_penalty = 10.0 * (temp - self.comfort_temp_max) ** 2
            else:
                comfort_penalty = 0.0
        else:
            # Unoccupied - more flexible
            if temp < self.temp_min + 2:
                comfort_penalty = 2.0 * (self.temp_min + 2 - temp) ** 2
            elif temp > self.temp_max - 2:
                comfort_penalty = 2.0 * (temp - (self.temp_max - 2)) ** 2
            else:
                comfort_penalty = 0.0

        reward = -(energy_cost + comfort_penalty)

        return reward

    def _check_comfort_violation(self) -> bool:
        """Check if current temperature violates comfort bounds"""
        if self.occupancy > 0:
            return (self.current_temp < self.comfort_temp_min or
                    self.current_temp > self.comfort_temp_max)
        return False

    def get_state_dict(self) -> Dict:
        """Get current state as dictionary"""
        return {
            'current_temp': float(self.current_temp),
            'outdoor_temp': float(self.outdoor_temp),
            'occupancy': float(self.occupancy),
            'hour': int(self.hour),
            'day': int(self.day),
            'step_count': int(self.step_count),
            'comfort_min': float(self.comfort_temp_min),
            'comfort_max': float(self.comfort_temp_max)
        }


class BaselineController:
    """
    Traditional thermostat baseline controller
    """

    def __init__(self):
        self.setpoint_occupied = 22.5
        self.setpoint_unoccupied = 20.0
        self.deadband = 1.0

    def act(self, state: np.ndarray) -> int:
        """
        Choose action based on simple thermostat logic

        Args:
            state: Current state vector

        Returns:
            action: 0 (decrease), 1 (maintain), 2 (increase)
        """
        current_temp = state[0]
        occupancy = state[2]

        # Set target based on occupancy
        if occupancy > 0.5:
            target = self.setpoint_occupied
        else:
            target = self.setpoint_unoccupied

        # Apply deadband control
        if current_temp < target - self.deadband:
            return 2  # Increase
        elif current_temp > target + self.deadband:
            return 0  # Decrease
        else:
            return 1  # Maintain