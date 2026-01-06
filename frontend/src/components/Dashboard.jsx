import React, { useState, useEffect } from 'react';
import { Thermometer, Zap, Users, Clock, TrendingDown, AlertTriangle } from 'lucide-react';
import StatsCard from './StatsCard';
import ControlPanel from './ControlPanel';
import TemperatureChart from './TemperatureChart';
import EnergyChart from './EnergyChart';
import websocketService from '../services/websocket';
import { startSimulation, stopSimulation, resetSimulation, getModelsInfo } from '../services/api';

const Dashboard = () => {
  const [isRunning, setIsRunning] = useState(false);
  const [mode, setMode] = useState('dqn');
  const [currentData, setCurrentData] = useState(null);
  const [historyData, setHistoryData] = useState([]);
  const [stats, setStats] = useState({
    total_energy: 0,
    comfort_violations: 0,
    steps: 0
  });
  const [modelsInfo, setModelsInfo] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
  // Load models info
  loadModelsInfo();

  // Connect to WebSocket with error handling
  const handleWSMessage = (data) => {
    console.log('Dashboard received:', data.type || 'data');
    
    if (data.type === 'initial_state') {
      console.log('Received initial state');
      setIsRunning(data.running);
      setMode(data.mode);
      setError(null); // Clear any previous errors
    } else if (data.type === 'simulation_complete') {
      console.log('Simulation completed');
      setIsRunning(false);
      setStats(data.stats);
    } else if (data.timestamp !== undefined) {
      // Regular simulation data
      setCurrentData(data);
      setStats(data.stats);
      setHistoryData(prev => [...prev.slice(-100), data]);
      setError(null); // Clear error on successful data
    }
  };

  const handleWSError = (error) => {
    console.error('WebSocket connection error:', error);
    setError('Connection lost. Attempting to reconnect...');
  };

  websocketService.connect(handleWSMessage, handleWSError);

  // Cleanup on unmount
  return () => {
    websocketService.disconnect();
  };
}, []);

  const loadModelsInfo = async () => {
    try {
      const info = await getModelsInfo();
      setModelsInfo(info);
    } catch (error) {
      console.error('Error loading models info:', error);
    }
  };

  const handleStart = async () => {
    try {
      await startSimulation(mode);
      setIsRunning(true);
      setHistoryData([]);
      setError(null);
    } catch (error) {
      console.error('Error starting simulation:', error);
      setError('Failed to start simulation. Check backend connection.');
    }
  };

  const handleStop = async () => {
    try {
      await stopSimulation();
      setIsRunning(false);
    } catch (error) {
      console.error('Error stopping simulation:', error);
    }
  };

  const handleReset = async () => {
    try {
      await resetSimulation();
      setHistoryData([]);
      setCurrentData(null);
      setStats({
        total_energy: 0,
        comfort_violations: 0,
        steps: 0
      });
      setError(null);
    } catch (error) {
      console.error('Error resetting simulation:', error);
    }
  };

  const handleModeChange = (newMode) => {
    setMode(newMode);
  };

  const getOccupancyStatus = () => {
    if (!currentData) return 'Unknown';
    return currentData.occupancy > 0.5 ? 'Occupied' : 'Unoccupied';
  };

  const getActionIcon = () => {
    if (!currentData) return '⏸️';
    const actions = ['🔽', '⏸️', '🔼'];
    return actions[currentData.action] || '⏸️';
  };

  if (error) {
    return (
      <div className="error">
        <AlertTriangle size={48} />
        <p>{error}</p>
        <p>Make sure the backend is running on http://127.0.0.1:8000</p>
      </div>
    );
  }

  return (
    <div className="dashboard">
      <div className="stats-grid">
        <StatsCard
          icon={Thermometer}
          title="Temperature"
          value={currentData ? `${currentData.temperature.toFixed(1)}°C` : '--'}
          subtitle={`Outdoor: ${currentData ? currentData.outdoor_temp.toFixed(1) : '--'}°C`}
          color="#667eea"
        />
        <StatsCard
          icon={Zap}
          title="Energy"
          value={currentData ? `${currentData.energy.toFixed(1)} kWh` : '--'}
          subtitle={`Total: ${stats.total_energy.toFixed(1)} kWh`}
          color="#48bb78"
        />
        <StatsCard
          icon={Users}
          title="Occupancy"
          value={getOccupancyStatus()}
          subtitle={`Hour: ${currentData ? currentData.hour : '--'}`}
          color="#ed8936"
        />
        <StatsCard
          icon={Clock}
          title="Simulation Time"
          value={`${stats.steps} hrs`}
          subtitle={`Day ${currentData ? currentData.day + 1 : '--'}`}
          color="#9f7aea"
        />
      </div>

      <ControlPanel
        isRunning={isRunning}
        mode={mode}
        onStart={handleStart}
        onStop={handleStop}
        onReset={handleReset}
        onModeChange={handleModeChange}
      />

      {currentData && (
        <div className="action-indicator">
          <span className="action-indicator-label">Current Action:</span>
          <span className="action-indicator-value">
            {getActionIcon()} {currentData.action_name}
          </span>
        </div>
      )}

      <div className="charts-grid">
        <TemperatureChart
          data={historyData}
          comfortMin={currentData?.comfort_min || 21}
          comfortMax={currentData?.comfort_max || 24}
        />
        <EnergyChart data={historyData} />
      </div>

      <div className="comparison-grid">
        <div className="comparison-card">
          <h4>📊 Performance Metrics</h4>
          <div className="comparison-stat">
            <span className="comparison-label">Total Energy:</span>
            <span className="comparison-value">{stats.total_energy.toFixed(1)} kWh</span>
          </div>
          <div className="comparison-stat">
            <span className="comparison-label">Comfort Violations:</span>
            <span className="comparison-value">{stats.comfort_violations} hrs</span>
          </div>
          <div className="comparison-stat">
            <span className="comparison-label">Simulation Hours:</span>
            <span className="comparison-value">{stats.steps}</span>
          </div>
        </div>

        {modelsInfo && (
          <div className="comparison-card">
            <h4>🤖 AI Models Info</h4>
            <div className="comparison-stat">
              <span className="comparison-label">LSTM Accuracy:</span>
              <span className="comparison-value">88.06%</span>
            </div>
            <div className="comparison-stat">
              <span className="comparison-label">LSTM Parameters:</span>
              <span className="comparison-value">{modelsInfo.lstm.total_parameters.toLocaleString()}</span>
            </div>
            <div className="comparison-stat">
              <span className="comparison-label">DQN Parameters:</span>
              <span className="comparison-value">{modelsInfo.dqn.total_parameters.toLocaleString()}</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default Dashboard;