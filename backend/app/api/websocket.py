"""
WebSocket Handler
Provides real-time simulation updates to frontend
"""

from fastapi import WebSocket, WebSocketDisconnect
import asyncio
import json
import numpy as np
from typing import List

class ConnectionManager:
    """Manages WebSocket connections"""

    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        """Accept new connection"""
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"✓ WebSocket client connected. Total connections: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        """Remove connection"""
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        print(f"✗ WebSocket client disconnected. Total connections: {len(self.active_connections)}")

    async def broadcast(self, message: dict):
        """Send message to all connected clients"""
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception as e:
                print(f"Error sending to client: {e}")
                disconnected.append(connection)

        # Remove disconnected clients
        for conn in disconnected:
            self.disconnect(conn)

manager = ConnectionManager()

async def simulation_loop(simulation_state: dict):
    """
    Main simulation loop - runs continuously when simulation is active
    """
    while True:
        try:
            if simulation_state['running'] and len(manager.active_connections) > 0:
                sim = simulation_state['simulator']

                # Get current state
                state = sim._get_state()

                # Choose action based on mode
                if simulation_state['mode'] == 'dqn':
                    action = simulation_state['dqn_controller'].act(state, explore=False)
                    q_values = simulation_state['dqn_controller'].get_q_values(state)
                    action_name = simulation_state['dqn_controller'].get_action_name(action)
                else:
                    action = simulation_state['baseline_controller'].act(state)
                    q_values = [0, 0, 0]
                    action_names = ['Decrease', 'Maintain', 'Increase']
                    action_name = action_names[action]

                # Take step
                next_state, reward, done, info = sim.step(action)

                # Update stats
                simulation_state['stats']['total_energy'] += info['energy']
                simulation_state['stats']['steps'] += 1
                if info['comfort_violation']:
                    simulation_state['stats']['comfort_violations'] += 1

                # Create data packet
                data = {
                    'timestamp': simulation_state['stats']['steps'],
                    'temperature': float(info['temp']),
                    'outdoor_temp': float(info['outdoor_temp']),
                    'energy': float(info['energy']),
                    'occupancy': float(info['occupancy']),
                    'hour': int(info['hour']),
                    'day': int(info['day']),
                    'action': int(action),
                    'action_name': action_name,
                    'q_values': [float(q) for q in q_values],
                    'comfort_violation': bool(info['comfort_violation']),
                    'comfort_min': float(sim.comfort_temp_min),
                    'comfort_max': float(sim.comfort_temp_max),
                    'reward': float(reward),
                    'stats': {
                        'total_energy': float(simulation_state['stats']['total_energy']),
                        'comfort_violations': int(simulation_state['stats']['comfort_violations']),
                        'steps': int(simulation_state['stats']['steps'])
                    },
                    'done': done
                }

                # Add to history
                simulation_state['history'].append(data)

                # Broadcast to all clients
                await manager.broadcast(data)

                # Check if done
                if done:
                    simulation_state['running'] = False
                    await manager.broadcast({
                        'type': 'simulation_complete',
                        'stats': simulation_state['stats']
                    })

                # Wait before next step (simulation speed)
                await asyncio.sleep(0.5)
            else:
                # Idle when not running
                await asyncio.sleep(0.1)
        except Exception as e:
            print(f"Error in simulation loop: {e}")
            await asyncio.sleep(1)

async def websocket_endpoint(websocket: WebSocket, simulation_state: dict):
    """
    WebSocket endpoint handler
    """
    await manager.connect(websocket)

    try:
        # Send initial state
        if simulation_state['simulator'] is not None:
            initial_data = {
                'type': 'initial_state',
                'state': simulation_state['simulator'].get_state_dict(),
                'running': simulation_state['running'],
                'mode': simulation_state['mode']
            }
            await websocket.send_json(initial_data)
            print("✓ Sent initial state to client")

        # Keep connection alive
        while True:
            try:
                # Wait for messages from client (for heartbeat)
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                # Send pong response
                await websocket.send_json({"type": "pong", "message": "alive"})
            except asyncio.TimeoutError:
                # Send ping to keep connection alive
                await websocket.send_json({"type": "ping"})

    except WebSocketDisconnect:
        manager.disconnect(websocket)
        print("Client disconnected normally")
    except Exception as e:
        print(f"WebSocket error: {e}")
        manager.disconnect(websocket)