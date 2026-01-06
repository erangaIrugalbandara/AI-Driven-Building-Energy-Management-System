import React from 'react';
import { Play, Pause, RotateCcw } from 'lucide-react';

const ControlPanel = ({ 
  isRunning, 
  mode, 
  onStart, 
  onStop, 
  onReset, 
  onModeChange 
}) => {
  return (
    <div className="control-panel">
      <div className="control-buttons">
        <button 
          className="btn btn-primary" 
          onClick={onStart}
          disabled={isRunning}
        >
          <Play size={20} />
          Start Simulation
        </button>
        
        <button 
          className="btn btn-secondary" 
          onClick={onStop}
          disabled={!isRunning}
        >
          <Pause size={20} />
          Stop
        </button>
        
        <button 
          className="btn btn-tertiary" 
          onClick={onReset}
          disabled={isRunning}
        >
          <RotateCcw size={20} />
          Reset
        </button>
      </div>
      
      <div className="mode-selector">
        <label>Control Mode:</label>
        <select 
          value={mode} 
          onChange={(e) => onModeChange(e.target.value)}
          disabled={isRunning}
        >
          <option value="dqn">AI Control (DQN)</option>
          <option value="baseline">Baseline (Thermostat)</option>
        </select>
        <span className={`status-badge ${isRunning ? 'status-running' : 'status-stopped'}`}>
          {isRunning ? '● Running' : '○ Stopped'}
        </span>
      </div>
    </div>
  );
};

export default ControlPanel;