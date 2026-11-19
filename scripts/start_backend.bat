@echo off
echo ========================================================
echo Starting Nepali Legal RAG Backend with CUDA GPU Support
echo ========================================================

REM Activate the virtual environment
call venv\Scripts\activate.bat

REM Run the FastAPI backend
python backend\api.py

pause
