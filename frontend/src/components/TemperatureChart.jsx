import React from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, ReferenceLine } from 'recharts';

const TemperatureChart = ({ data, comfortMin, comfortMax }) => {
  return (
    <div className="chart-card">
      <h3>🌡️ Temperature Control</h3>
      <ResponsiveContainer width="100%" height={300}>
        <LineChart data={data}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis 
            dataKey="timestamp" 
            label={{ value: 'Time (hours)', position: 'insideBottom', offset: -5 }} 
          />
          <YAxis 
            label={{ value: 'Temperature (°C)', angle: -90, position: 'insideLeft' }}
            domain={[18, 28]}
          />
          <Tooltip />
          <Legend />
          <ReferenceLine y={comfortMin} stroke="#ff6b6b" strokeDasharray="3 3" label="Min Comfort" />
          <ReferenceLine y={comfortMax} stroke="#ff6b6b" strokeDasharray="3 3" label="Max Comfort" />
          <Line 
            type="monotone" 
            dataKey="temperature" 
            stroke="#667eea" 
            strokeWidth={2}
            dot={false}
            name="Indoor Temp"
          />
          <Line 
            type="monotone" 
            dataKey="outdoor_temp" 
            stroke="#48bb78" 
            strokeWidth={2}
            dot={false}
            name="Outdoor Temp"
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
};

export default TemperatureChart;