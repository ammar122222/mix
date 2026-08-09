@echo off
REM Install script for Local AAA 3D Asset Generator
REM Target: Windows 10/11 with Python 3.11

echo ============================================================
echo Local AAA 3D Asset Generator - Installation Script
echo ============================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.11 from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation
    pause
    exit /b 1
)

echo [1/5] Checking Python version...
python --version

REM Create virtual environment
echo.
echo [2/5] Creating virtual environment...
if exist "venv" (
    echo Virtual environment already exists. Skipping creation.
) else (
    python -m venv venv
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment
        pause
        exit /b 1
    )
)

REM Activate virtual environment
echo.
echo [3/5] Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo.
echo [4/5] Upgrading pip...
python -m pip install --upgrade pip

REM Install PyTorch with CUDA 11.8 first
echo.
echo [5/5a] Installing PyTorch with CUDA 11.8 support...
echo This may take several minutes...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

if errorlevel 1 (
    echo WARNING: PyTorch CUDA installation failed, installing CPU version...
    pip install torch torchvision torchaudio
)

REM Install other requirements
echo.
echo [5/5b] Installing remaining dependencies...
echo This may take several minutes...
pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo ERROR: Some packages failed to install
    echo Try installing them manually:
    echo   pip install transformers accelerate huggingface_hub trimesh numpy Pillow tqdm
    pause
    exit /b 1
)

REM Verify installation
echo.
echo ============================================================
echo Verifying installation...
echo ============================================================
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import transformers; print(f'Transformers version: {transformers.__version__}')"
python -c "import trimesh; print(f'Trimesh version: {trimesh.__version__}')"

echo.
echo ============================================================
echo Installation Complete!
echo ============================================================
echo.
echo Next steps:
echo 1. Download models: python download_models.py
echo    OR with HuggingFace token: python download_models.py --token YOUR_TOKEN
echo.
echo 2. Generate 3D assets: python generate_ensemble.py -i input_image.png -o output_name
echo.
echo 3. Or use the batch files: run_all.bat
echo.
echo To activate the environment manually:
echo   call venv\Scripts\activate
echo.
pause
