"""
REST API Routes
Handles HTTP requests for simulation control and data
"""

from fastapi import APIRouter, HTTPException
from typing import Dict, Optional
import numpy as np

router = APIRouter()

# Global simulation state
simulation_state = {
    'running': False,
    'simulator': None,
    'lstm_predictor': None,
    'dqn_controller': None,
    'baseline_controller': None,
    'mode': 'dqn',  # 'dqn' or 'baseline'
    'history': [],
    'stats': {}
}


@router.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "AI Building Energy Management System API",
        "version": "1.0.0",
        "endpoints": [
            "/api/status",
            "/api/models/info",
            "/api/simulation/start",
            "/api/simulation/stop",
            "/api/simulation/reset",
            "/api/prediction"
        ]
    }


@router.get("/api/status")
async def get_status():
    """Get current system status"""
    if simulation_state['simulator'] is None:
        return {
            "initialized": False,
            "running": False,
            "message": "System not initialized"
        }

    sim = simulation_state['simulator']
    state_dict = sim.get_state_dict()

    return {
        "initialized": True,
        "running": simulation_state['running'],
        "mode": simulation_state['mode'],
        "current_state": state_dict,
        "history_length": len(simulation_state['history']),
        "stats": simulation_state.get('stats', {})
    }


@router.get("/api/models/info")
async def get_models_info():
    """Get information about loaded models"""
    if simulation_state['lstm_predictor'] is None or simulation_state['dqn_controller'] is None:
        raise HTTPException(status_code=400, detail="Models not loaded")

    return {
        "lstm": simulation_state['lstm_predictor'].get_model_info(),
        "dqn": simulation_state['dqn_controller'].get_model_info()
    }


@router.post("/api/simulation/start")
async def start_simulation(mode: Optional[str] = 'dqn'):
    """
    Start simulation

    Args:
        mode: 'dqn' or 'baseline'
    """
    if simulation_state['simulator'] is None:
        raise HTTPException(status_code=400, detail="System not initialized")

    if mode not in ['dqn', 'baseline']:
        raise HTTPException(status_code=400, detail="Mode must be 'dqn' or 'baseline'")

    simulation_state['mode'] = mode
    simulation_state['running'] = True
    simulation_state['history'] = []
    simulation_state['stats'] = {
        'total_energy': 0,
        'comfort_violations': 0,
        'steps': 0
    }

    # Reset simulator
    simulation_state['simulator'].reset()

    return {
        "message": f"Simulation started in {mode} mode",
        "mode": mode,
        "running": True
    }


@router.post("/api/simulation/stop")
async def stop_simulation():
    """Stop simulation"""
    simulation_state['running'] = False

    return {
        "message": "Simulation stopped",
        "running": False,
        "final_stats": simulation_state.get('stats', {})
    }


@router.post("/api/simulation/reset")
async def reset_simulation():
    """Reset simulation to initial state"""
    if simulation_state['simulator'] is None:
        raise HTTPException(status_code=400, detail="System not initialized")

    simulation_state['running'] = False
    simulation_state['history'] = []
    simulation_state['stats'] = {
        'total_energy': 0,
        'comfort_violations': 0,
        'steps': 0
    }

    simulation_state['simulator'].reset()

    return {
        "message": "Simulation reset",
        "running": False
    }


@router.get("/api/prediction")
async def get_prediction():
    """Get LSTM energy prediction for next 24 hours"""
    if simulation_state['lstm_predictor'] is None:
        raise HTTPException(status_code=400, detail="LSTM model not loaded")

    if simulation_state['simulator'] is None:
        raise HTTPException(status_code=400, detail="Simulator not initialized")

    # Get current state
    sim = simulation_state['simulator']
    current_state = sim.get_state_dict()

    # Get prediction
    predictions = simulation_state['lstm_predictor'].predict_next_24h(current_state)

    return {
        "predictions": predictions.tolist(),
        "hours": list(range(1, 25)),
        "unit": "kWh",
        "current_state": current_state
    }


@router.get("/api/history")
async def get_history(limit: Optional[int] = 100):
    """
    Get simulation history

    Args:
        limit: Maximum number of records to return
    """
    history = simulation_state['history']

    if limit:
        history = history[-limit:]

    return {
        "history": history,
        "count": len(history),
        "stats": simulation_state.get('stats', {})
    }


def set_simulation_components(simulator, lstm_predictor, dqn_controller, baseline_controller):
    """Set simulation components (called from main.py)"""
    simulation_state['simulator'] = simulator
    simulation_state['lstm_predictor'] = lstm_predictor
    simulation_state['dqn_controller'] = dqn_controller
    simulation_state['baseline_controller'] = baseline_controller


def get_simulation_state():
    """Get simulation state (for WebSocket)"""
    return simulation_state