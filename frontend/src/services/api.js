import axios from 'axios';

const API_BASE_URL = 'http://127.0.0.1:8000';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const getStatus = async () => {
  const response = await api.get('/api/status');
  return response.data;
};

export const getModelsInfo = async () => {
  const response = await api.get('/api/models/info');
  return response.data;
};

export const startSimulation = async (mode = 'dqn') => {
  const response = await api.post(`/api/simulation/start?mode=${mode}`);
  return response.data;
};

export const stopSimulation = async () => {
  const response = await api.post('/api/simulation/stop');
  return response.data;
};

export const resetSimulation = async () => {
  const response = await api.post('/api/simulation/reset');
  return response.data;
};

export const getPrediction = async () => {
  const response = await api.get('/api/prediction');
  return response.data;
};

export const getHistory = async (limit = 100) => {
  const response = await api.get(`/api/history?limit=${limit}`);
  return response.data;
};

export default api;