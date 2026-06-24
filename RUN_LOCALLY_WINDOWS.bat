@echo off
echo Installing requirements...
pip install -r requirements.txt
echo Starting CLARA at http://localhost:8000
uvicorn api:app --host 0.0.0.0 --port 8000
pause
