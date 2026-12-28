@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Equora Research - Forecast, Swing Decision ^& Equity Research
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] Membuat virtual environment (.venv)...
    python -m venv .venv
    if errorlevel 1 (
        echo Gagal membuat .venv. Pastikan Python 3.10+ sudah terpasang.
        pause
        exit /b 1
    )
    echo [2/2] Menginstal dependensi dari requirements.txt...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Gagal menginstal dependensi. Cek koneksi internet Anda.
        pause
        exit /b 1
    )
)

echo Menjalankan Equora Research di http://localhost:8501 ...
echo (Tekan Ctrl+C di jendela ini untuk menghentikan server)
echo.
".venv\Scripts\python.exe" -m streamlit run streamlit_app.py

if errorlevel 1 (
    echo.
    echo Aplikasi berhenti dengan error.
    pause
)
endlocal
