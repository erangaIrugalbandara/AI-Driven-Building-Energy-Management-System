"""
Backend Server Launcher
Run this file to start the FastAPI server
"""

import uvicorn

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("Starting AI Building Energy Management Backend...")
    print("=" * 80 + "\n")

    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info"
    )