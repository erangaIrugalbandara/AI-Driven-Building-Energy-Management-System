import React from 'react';
import Dashboard from './components/Dashboard';

function App() {
  return (
    <div className="app-container">
      <header className="header">
        <h1>🏢 AI Building Energy Management System</h1>
        <p>LSTM Energy Prediction + DQN Control</p>        
      </header>
      <Dashboard />
    </div>
  );
}

export default App;