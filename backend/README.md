### How to Run

**Requirements:** Python 3.13, Node.js 18+, and (optional) Arduino Uno + Arduino IDE.
No Docker needed. Without an Arduino the backend runs in simulation mode.

**Step 0 — One-time setup (Windows / PowerShell)**
```powershell
# Backend
cd backend
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
cd ..

# Frontend
cd frontend
npm install
cd ..
```

**Step 1 — Upload Arduino firmware (optional, hardware only)**
Open `backend/arduino/traffic_controller.ino` in Arduino IDE and upload it to the Arduino Uno.
Then set the serial port in `backend/.env`, for example `RESCUEWAY_ARDUINO_PORT=COM20`.

**Step 2 — Train RL agent (run once)**
```powershell
cd backend
.venv\Scripts\python.exe train_offline.py --episodes 25000 --seed 42
cd ..
```
(held-out pattern for train/test split defaults to `rush_hour`; see `ARCHITECTURE.md`
Part 8.8/8.11 for the multi-seed variance methodology if retraining for research purposes)

**Step 3 — Start backend** (Window 1)
```powershell
cd backend
.venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

**Step 4 — Start frontend** (Window 2)
```powershell
cd frontend
npm run dev
```

**Step 5 — Open dashboard**
http://localhost:5173

Press `Ctrl+C` in each window to stop.

**Optional: one-click launcher.** Save as `start_rescueway.bat` in the project root and double-click it:
```bat
@echo off
start "RescueWay Backend" cmd /k "cd /d "%~dp0backend" && .venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000"
timeout /t 5 >nul
start "RescueWay Frontend" cmd /k "cd /d "%~dp0frontend" && npm run dev"
timeout /t 5 >nul
start http://localhost:5173
```