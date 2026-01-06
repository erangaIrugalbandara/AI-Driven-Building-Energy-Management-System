"""
FastAPI Main Application
Entry point for the backend API server
"""

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
import asyncio
from pathlib import Path

from app.api import routes, websocket
from app.models.building_simulator import BuildingSimulator, BaselineController
from app.models.lstm_predictor import LSTMPredictor
from app.models.dqn_controller import DQNController

# Create FastAPI app
app = FastAPI(
    title="AI Building Energy Management System",
    description="Backend API for LSTM + DQN building control",
    version="1.0.0"
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include REST API routes
app.include_router(routes.router)


@app.on_event("startup")
async def startup_event():
    """Initialize models and simulator on startup"""
    print("=" * 80)
    print("AI BUILDING ENERGY MANAGEMENT SYSTEM - BACKEND")
    print("=" * 80)

    # Paths to saved models
    base_path = Path("saved_models")

    lstm_path = base_path / "lstm_energy_prediction_model.h5"
    dqn_path = base_path / "dqn_control_agent.h5"
    scaler_X_path = base_path / "scaler_X.pkl"
    scaler_y_path = base_path / "scaler_y.pkl"
    feature_cols_path = base_path / "feature_columns.npy"

    # Check if files exist
    if not all([lstm_path.exists(), dqn_path.exists(),
                scaler_X_path.exists(), scaler_y_path.exists(),
                feature_cols_path.exists()]):
        print("✗ Error: Model files not found in 'saved_models' folder")
        print("  Please copy your trained models to backend/saved_models/")
        return

    print("\n[1/4] Loading LSTM Predictor...")
    lstm_predictor = LSTMPredictor(
        str(lstm_path),
        str(scaler_X_path),
        str(scaler_y_path),
        str(feature_cols_path)
    )

    print("\n[2/4] Loading DQN Controller...")
    dqn_controller = DQNController(str(dqn_path))

    print("\n[3/4] Initializing Building Simulator...")
    simulator = BuildingSimulator()
    print("✓ Building simulator ready")

    print("\n[4/4] Initializing Baseline Controller...")
    baseline_controller = BaselineController()
    print("✓ Baseline controller ready")

    # Set components in routes module
    routes.set_simulation_components(
        simulator,
        lstm_predictor,
        dqn_controller,
        baseline_controller
    )

    print("\n" + "=" * 80)
    print("SYSTEM READY!")
    print("=" * 80)
    print("API Documentation: http://127.0.0.1:8000/docs")
    print("WebSocket: ws://127.0.0.1:8000/ws/simulation")
    print("=" * 80 + "\n")

    # Start simulation loop in background
    asyncio.create_task(websocket.simulation_loop(routes.get_simulation_state()))


@app.websocket("/ws/simulation")
async def websocket_handler(ws: WebSocket):
    """WebSocket endpoint for real-time updates"""
    await websocket.websocket_endpoint(ws, routes.get_simulation_state())


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "Backend is running"}