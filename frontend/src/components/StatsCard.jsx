import React from 'react';

const StatsCard = ({ icon: Icon, title, value, subtitle, color = '#667eea' }) => {
  return (
    <div className="stat-card">
      <div className="stat-card-header" style={{ color }}>
        {Icon && <Icon />}
        <span className="stat-card-title">{title}</span>
      </div>
      <div className="stat-card-value">{value}</div>
      {subtitle && <div className="stat-card-subtitle">{subtitle}</div>}
    </div>
  );
};

export default StatsCard;