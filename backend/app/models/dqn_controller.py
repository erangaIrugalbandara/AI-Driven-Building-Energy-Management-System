"""
DQN Control Agent Wrapper
Loads and runs DQN agent for HVAC control decisions
"""

import numpy as np
from tensorflow.keras.models import load_model


class DQNController:
    """
    Wrapper for DQN control agent
    """

    def __init__(self, model_path: str):
        """
        Initialize DQN controller

        Args:
            model_path: Path to DQN .h5 model
        """
        self.model = load_model(model_path)
        self.action_names = ['Decrease (-1°C)', 'Maintain (0°C)', 'Increase (+1°C)']

        print(f"✓ DQN model loaded: {self.model.count_params():,} parameters")

    def act(self, state: np.ndarray, explore: bool = False, epsilon: float = 0.0) -> int:
        """
        Choose action based on current state

        Args:
            state: Current state vector (9 dimensions)
            explore: Whether to use epsilon-greedy exploration
            epsilon: Exploration rate

        Returns:
            action: 0 (decrease), 1 (maintain), 2 (increase)
        """
        if explore and np.random.random() < epsilon:
            return np.random.randint(0, 3)

        # Get Q-values for all actions
        q_values = self.model.predict(state.reshape(1, -1), verbose=0)[0]

        # Choose action with highest Q-value
        action = np.argmax(q_values)

        return int(action)

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """
        Get Q-values for all actions

        Args:
            state: Current state vector

        Returns:
            Q-values for [decrease, maintain, increase]
        """
        q_values = self.model.predict(state.reshape(1, -1), verbose=0)[0]
        return q_values

    def get_action_name(self, action: int) -> str:
        """Get human-readable action name"""
        return self.action_names[action]

    def get_model_info(self) -> dict:
        """Get model information"""
        return {
            'total_parameters': int(self.model.count_params()),
            'state_dimensions': 9,
            'action_space': 3,
            'architecture': 'Dense (128-64-32)',
            'actions': self.action_names
        }