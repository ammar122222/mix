@echo off
REM Run only the TRELLIS-2 stage for geometry refinement
REM Usage: run_trellis.bat input_image.png [output_name]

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
    echo Usage: run_trellis.bat input_image.png [output_name]
    echo Example: run_trellis.bat my_character.png character_001
    pause
    exit /b 1
)

set INPUT_IMAGE=%~1
set OUTPUT_NAME=%~2

echo ============================================================
echo Running TRELLIS-2 Geometry Refinement Only
echo ============================================================
echo Input: %INPUT_IMAGE%
if not "%OUTPUT_NAME%"=="" echo Output: %OUTPUT_NAME%
echo.

REM Run the pipeline with other models skipped
python generate_ensemble.py -i "%INPUT_IMAGE%" -o "%OUTPUT_NAME%" --skip tripsr pixel3d hunyuan3d

if errorlevel 1 (
    echo.
    echo Pipeline failed. Check the error messages above.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo TRELLIS-2 refinement completed!
echo ============================================================
pause
