import React from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';

const EnergyChart = ({ data, title = "Energy Consumption" }) => {
  return (
    <div className="chart-card">
      <h3>⚡ {title}</h3>
      <ResponsiveContainer width="100%" height={300}>
        <BarChart data={data}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis 
            dataKey="timestamp" 
            label={{ value: 'Time (hours)', position: 'insideBottom', offset: -5 }} 
          />
          <YAxis 
            label={{ value: 'Energy (kWh)', angle: -90, position: 'insideLeft' }}
          />
          <Tooltip />
          <Legend />
          <Bar dataKey="energy" fill="#764ba2" name="Energy (kWh)" />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
};

export default EnergyChart;