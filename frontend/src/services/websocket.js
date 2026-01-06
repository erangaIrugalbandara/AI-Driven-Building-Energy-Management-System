const WS_URL = 'ws://127.0.0.1:8000/ws/simulation';

class WebSocketService {
  constructor() {
    this.ws = null;
    this.listeners = [];
    this.reconnectAttempts = 0;
    this.maxReconnectAttempts = 5;
    this.heartbeatInterval = null;
  }

  connect(onMessage, onError) {
    try {
      console.log('Connecting to WebSocket...');
      this.ws = new WebSocket(WS_URL);

      this.ws.onopen = () => {
        console.log('✓ WebSocket connected successfully');
        this.reconnectAttempts = 0;
        this.startHeartbeat();
      };

      this.ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          
          // Ignore ping/pong messages
          if (data.type === 'ping' || data.type === 'pong') {
            return;
          }
          
          console.log('Received data:', data.type || 'simulation data');
          
          if (onMessage) {
            onMessage(data);
          }
          this.listeners.forEach(listener => listener(data));
        } catch (error) {
          console.error('Error parsing WebSocket message:', error);
        }
      };

      this.ws.onerror = (error) => {
        console.error('WebSocket error:', error);
        if (onError) {
          onError(error);
        }
      };

      this.ws.onclose = (event) => {
        console.log('WebSocket disconnected:', event.code, event.reason);
        this.stopHeartbeat();
        
        // Only attempt reconnect if not a normal closure
        if (event.code !== 1000) {
          this.attemptReconnect(onMessage, onError);
        }
      };
    } catch (error) {
      console.error('Error connecting to WebSocket:', error);
      if (onError) {
        onError(error);
      }
    }
  }

  startHeartbeat() {
    // Send heartbeat every 10 seconds to keep connection alive
    this.heartbeatInterval = setInterval(() => {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.ws.send('heartbeat');
      }
    }, 10000);
  }

  stopHeartbeat() {
    if (this.heartbeatInterval) {
      clearInterval(this.heartbeatInterval);
      this.heartbeatInterval = null;
    }
  }

  attemptReconnect(onMessage, onError) {
    if (this.reconnectAttempts < this.maxReconnectAttempts) {
      this.reconnectAttempts++;
      const delay = 2000 * this.reconnectAttempts;
      console.log(`Reconnecting in ${delay/1000}s... (${this.reconnectAttempts}/${this.maxReconnectAttempts})`);
      
      setTimeout(() => {
        this.connect(onMessage, onError);
      }, delay);
    } else {
      console.error('Max reconnection attempts reached');
      if (onError) {
        onError(new Error('Failed to connect after multiple attempts'));
      }
    }
  }

  disconnect() {
    this.stopHeartbeat();
    if (this.ws) {
      this.ws.close(1000, 'Client disconnect');
      this.ws = null;
    }
  }

  addListener(callback) {
    this.listeners.push(callback);
  }

  removeListener(callback) {
    this.listeners = this.listeners.filter(listener => listener !== callback);
  }

  send(data) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(data));
    } else {
      console.warn('WebSocket not connected, cannot send data');
    }
  }

  isConnected() {
    return this.ws && this.ws.readyState === WebSocket.OPEN;
  }
}

export default new WebSocketService();