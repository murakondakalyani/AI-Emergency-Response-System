@echo off
cd /d "%~dp0"
set EMERGENCY_DB=%~dp0data\incidents.db
set PY=.venv\Scripts\python.exe
if not exist %PY% (
    echo First run: creating environment and installing packages. This can take several minutes.
    python -m venv .venv || goto :fail
)
%PY% -c "import streamlit, streamlit_folium, sklearn, networkx, scipy, geopy" 2>nul
if errorlevel 1 %PY% -m pip install -r requirements.txt || goto :fail
if not exist models\severity_model.pkl %PY% -m ml.train_severity || goto :fail
if not exist models\traffic_lstm.npz %PY% -m dl.train_traffic || goto :fail
%PY% -m streamlit run app.py %*
goto :eof
:fail
echo Setup failed. See the message above.
pause
exit /b 1
