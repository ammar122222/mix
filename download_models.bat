@echo off
REM Download all required models from HuggingFace
REM Usage: download_models.bat [--token YOUR_TOKEN]

setlocal enabledelayedexpansion

REM Activate virtual environment
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
) else (
    echo Virtual environment not found. Please run install_windows.bat first.
    pause
    exit /b 1
)

echo ============================================================
echo Model Downloader for 3D Asset Generator
echo ============================================================
echo.
echo This will download the following models from HuggingFace:
echo   - stabilityai/TripoSR
echo   - TencentARC/Pixel3D
echo   - microsoft/TRELLIS-2
echo   - tencent/Hunyuan3D-2.1
echo.
echo Total size: Approximately 20-40 GB (depending on models)
echo.

REM Check for token argument
if "%~1"=="--token" (
    echo Downloading with provided token...
    python download_models.py --token %~2
) else (
    echo Downloading without token (some models may require authentication)...
    python download_models.py
)

if errorlevel 1 (
    echo.
    echo Download failed or incomplete.
    echo Some models require you to:
    echo   1. Create a HuggingFace account: https://huggingface.co/
    echo   2. Accept the model's terms on its page
    echo   3. Generate a token: https://huggingface.co/settings/tokens
    echo   4. Run: download_models.bat --token YOUR_TOKEN_HERE
    pause
    exit /b 1
)

echo.
echo ============================================================
echo Models downloaded successfully!
echo You can now run the generation pipeline.
echo ============================================================
pause
