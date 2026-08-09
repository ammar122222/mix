@echo off
REM Run only the TripoSR stage for fast base mesh generation
REM Usage: run_tripsr.bat input_image.png [output_name]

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
    echo Usage: run_tripsr.bat input_image.png [output_name]
    echo Example: run_tripsr.bat my_character.png character_001
    pause
    exit /b 1
)

set INPUT_IMAGE=%~1
set OUTPUT_NAME=%~2

echo ============================================================
echo Running TripoSR Base Mesh Generation Only
echo ============================================================
echo Input: %INPUT_IMAGE%
if not "%OUTPUT_NAME%"=="" echo Output: %OUTPUT_NAME%
echo.

REM Run the pipeline with other models skipped
python generate_ensemble.py -i "%INPUT_IMAGE%" -o "%OUTPUT_NAME%" --skip pixel3d trellis2 hunyuan3d

if errorlevel 1 (
    echo.
    echo Pipeline failed. Check the error messages above.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo TripoSR base mesh completed!
echo ============================================================
pause
