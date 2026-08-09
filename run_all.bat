@echo off
REM Run the full Mixture of Experts pipeline
REM Usage: run_all.bat input_image.png [output_name]

setlocal enabledelayedexpansion

REM Activate virtual environment
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
) else (
    echo Virtual environment not found. Please run install_windows.bat first.
    pause
    exit /b 1
)

REM Check arguments
if "%~1"=="" (
    echo Usage: run_all.bat input_image.png [output_name]
    echo Example: run_all.bat my_character.png character_001
    pause
    exit /b 1
)

set INPUT_IMAGE=%~1
set OUTPUT_NAME=%~2

echo ============================================================
echo Running Full Mixture of Experts Pipeline
echo ============================================================
echo Input: %INPUT_IMAGE%
if not "%OUTPUT_NAME%"=="" echo Output: %OUTPUT_NAME%
echo.

REM Run the pipeline
python generate_ensemble.py -i "%INPUT_IMAGE%" -o "%OUTPUT_NAME%"

if errorlevel 1 (
    echo.
    echo Pipeline failed. Check the error messages above.
    echo Common issues:
    echo - Models not downloaded: Run download_models.py first
    echo - Input image not found: Check the file path
    echo - Out of memory: Close other applications and try again
    pause
    exit /b 1
)

echo.
echo ============================================================
echo Pipeline completed successfully!
echo Check the ./outputs directory for your 3D assets.
echo ============================================================
pause
