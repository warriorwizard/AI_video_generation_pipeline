@echo off
REM Helper script to run the pipeline with the correct Python environment
echo Activating .venv and running pipeline...
call .venv\Scripts\activate.bat
python main_pipeline.py
