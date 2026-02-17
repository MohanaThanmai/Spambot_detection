@echo off
echo ========================================================================
echo EMERGENCY FIX - Solving 100%% Accuracy Problem
echo ========================================================================
echo.

echo [Step 1/4] Stopping Flask app...
echo Please press Ctrl+C in the Flask terminal window to stop it
echo Then press any key here to continue...
pause >nul
echo.

echo [Step 2/4] Deleting old dataset and models...
if exist "datasets\spambot_dataset.csv" (
    del "datasets\spambot_dataset.csv"
    echo ✓ Old dataset deleted
) else (
    echo ! No old dataset found
)

if exist "models\best_model.pkl" del "models\best_model.pkl"
if exist "models\scaler.pkl" del "models\scaler.pkl"
if exist "models\model_metadata.json" del "models\model_metadata.json"
echo ✓ Old models deleted
echo.

echo [Step 3/4] Generating REALISTIC HARD dataset...
echo This will create overlapping features (NOT 100%% accuracy)
python generate_realistic_hard_dataset.py
if errorlevel 1 (
    echo.
    echo ✗ ERROR: Could not generate dataset
    echo Make sure generate_realistic_hard_dataset.py is in this folder
    pause
    exit /b 1
)
echo.

echo [Step 4/4] Training with improved models...
echo This should give 75-88%% accuracy (realistic!)
python train_improved_models.py
if errorlevel 1 (
    echo.
    echo ✗ ERROR: Could not train models
    echo Make sure train_improved_models.py is in this folder
    pause
    exit /b 1
)
echo.

echo ========================================================================
echo FIXED! Now restart Flask:
echo     python app.py
echo.
echo Then check dashboard - should show 75-88%% accuracy (NOT 100%%)
echo ========================================================================
pause