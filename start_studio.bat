@echo off
rem ViMax Studio: tunnel to the GPU server + the studio page. Close this window and the small "ViMax tunnel" window to stop.
cd /d "%~dp0"
set PYTHONUTF8=1
start "ViMax tunnel" /min .venv\Scripts\python.exe tunnel_keeper.py
start "" http://127.0.0.1:4200
.venv\Scripts\python.exe studio.py
