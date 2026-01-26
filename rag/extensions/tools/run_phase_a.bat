@echo off
REM Phase A: Open-Domain QA Evaluation (Windows)
REM Full reproduction of Table 1 from the RAG paper
REM
REM This script evaluates both RAG-Sequence and RAG-Token models on all QA datasets:
REM - Natural Questions (NQ)
REM - TriviaQA
REM - WebQuestions
REM
REM Prerequisites:
REM 1. Modal setup complete (modal run extensions\modal\modal_rag_eval.py::setup_all)
REM 2. DPR evaluation data prepared for all datasets
REM
REM Usage:
REM   extensions\tools\run_phase_a.bat                    - Run all evaluations (full dataset)
REM   extensions\tools\run_phase_a.bat --num-files 10     - Run with subset for testing
REM   extensions\tools\run_phase_a.bat --prepare          - Prepare data only (no Modal runs)
REM   extensions\tools\run_phase_a.bat --download         - Download results only
REM
REM Budget:
REM   Full dataset: ~$12-15 for all 6 evaluations
REM   Subset (--num-files 10): ~$1-2 for all evaluations

setlocal enabledelayedexpansion

REM Script directory
set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..\..") do set "ROOT_DIR=%%~fI"
set "EXT_DIR=%ROOT_DIR%\extensions"
cd /d "%ROOT_DIR%"

REM Configuration
set "MODELS=facebook/rag-sequence-nq facebook/rag-token-nq"
set "DATASETS=biencoder-nq-dev biencoder-trivia-dev biencoder-webq-dev"
set "RESULTS_DIR=%EXT_DIR%\results\phase_a"

REM Parse arguments
set "PREPARE_ONLY=0"
set "DOWNLOAD_ONLY=0"
set "NUM_FILES="

:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="--prepare" (
    set "PREPARE_ONLY=1"
    shift
    goto :parse_args
)
if /i "%~1"=="--download" (
    set "DOWNLOAD_ONLY=1"
    shift
    goto :parse_args
)
if /i "%~1"=="--num-files" (
    set "NUM_FILES=%~2"
    shift
    shift
    goto :parse_args
)
if /i "%~1"=="--help" goto :show_help
if /i "%~1"=="-h" goto :show_help
echo Unknown option: %~1
exit /b 1

:show_help
echo Phase A: Open-Domain QA Evaluation
echo.
echo Usage: %~nx0 [options]
echo.
echo Options:
echo   --prepare      Prepare data only (no Modal runs)
echo   --download     Download results only
echo   --num-files N  Use subset of N Arrow files for testing (e.g., 10)
echo   --help         Show this help message
exit /b 0

:args_done

REM Create results directory
if not exist "%RESULTS_DIR%" mkdir "%RESULTS_DIR%"

echo ========================================================================
echo PHASE A: Open-Domain QA Evaluation (RAG Paper Table 1)
echo ========================================================================
echo.
echo Models: %MODELS%
echo Datasets: %DATASETS%
echo Results directory: %RESULTS_DIR%
if defined NUM_FILES (
    set /a PASSAGES=NUM_FILES * 130000
    echo SUBSET MODE: Using %NUM_FILES% of 161 Arrow files (~!PASSAGES! passages^)
)
echo.

REM ============================================================================
REM Step 1: Data Preparation
REM ============================================================================

if "%PREPARE_ONLY%"=="1" goto :prepare_data
if "%DOWNLOAD_ONLY%"=="1" goto :download_results
goto :run_evaluations

:prepare_data
echo ========================================================================
echo Step 1: Preparing DPR evaluation data
echo ========================================================================
echo.

for %%D in (%DATASETS%) do (
    echo --- Processing %%D ---
    echo.
    echo Downloading and preparing data...

    REM Download DPR data (placeholder - would need Windows equivalent)
    echo Note: DPR data download should be done manually or via WSL
    echo Please ensure data exists in extensions\local\data\dpr_data\
    echo.
)

REM Upload to Modal
echo Uploading data to Modal volume...
modal run extensions\modal\modal_rag_eval.py::setup_dpr_data
echo.
echo Data preparation complete!

if "%PREPARE_ONLY%"=="1" exit /b 0

REM ============================================================================
REM Step 2: Run Evaluations
REM ============================================================================

:run_evaluations
echo ========================================================================
if defined NUM_FILES (
    echo Step 2: Running E2E evaluations on Modal (SUBSET MODE: %NUM_FILES% files^)
) else (
    echo Step 2: Running E2E evaluations on Modal (FULL DATASET^)
)
echo ========================================================================
echo.

set "MODEL_COUNT=0"
for %%M in (%MODELS%) do set /a MODEL_COUNT+=1
set "DATASET_COUNT=0"
for %%D in (%DATASETS%) do set /a DATASET_COUNT+=1
set /a TOTAL_RUNS=MODEL_COUNT * DATASET_COUNT
set "CURRENT_RUN=0"

for %%M in (%MODELS%) do (
    set "MODEL=%%M"
    set "MODEL_SHORT=!MODEL:facebook/=!"

    for %%D in (%DATASETS%) do (
        set /a CURRENT_RUN+=1
        set "DATASET=%%D"

        REM Get display name
        set "DATASET_DISPLAY=%%D"
        if "%%D"=="biencoder-nq-dev" set "DATASET_DISPLAY=NQ"
        if "%%D"=="biencoder-trivia-dev" set "DATASET_DISPLAY=TriviaQA"
        if "%%D"=="biencoder-webq-dev" set "DATASET_DISPLAY=WebQuestions"

        echo --- Run !CURRENT_RUN!/%TOTAL_RUNS%: !MODEL_SHORT! on !DATASET_DISPLAY! ---
        echo.
        echo   Starting evaluation...

        REM Run Modal evaluation (with optional subset mode)
        if defined NUM_FILES (
            modal run extensions\modal\modal_rag_eval.py::run_e2e --model "!MODEL!" --dataset "!DATASET!" --num-files %NUM_FILES%
        ) else (
            modal run extensions\modal\modal_rag_eval.py::run_e2e --model "!MODEL!" --dataset "!DATASET!"
        )

        echo   Completed!
        echo.
    )
)

echo All evaluations complete!
goto :download_results

REM ============================================================================
REM Step 3: Download Results
REM ============================================================================

:download_results
echo ========================================================================
echo Step 3: Downloading results from Modal
echo ========================================================================
echo.

REM List available results
echo Available results on Modal:
modal volume ls evaluation-results /results/ 2>nul
echo.

REM Download all results
echo Downloading to %RESULTS_DIR%...
modal volume get evaluation-results /results/ "%RESULTS_DIR%\" 2>nul

echo.
echo Downloaded files:
dir /b "%RESULTS_DIR%\"

if "%DOWNLOAD_ONLY%"=="1" goto :generate_summary

REM ============================================================================
REM Step 4: Generate Summary
REM ============================================================================

:generate_summary
echo ========================================================================
echo Step 4: Generating results summary
echo ========================================================================
echo.

set "SUMMARY_FILE=%RESULTS_DIR%\table1_summary.txt"

(
echo Table 1: Open-Domain QA (Exact Match %%^)
echo ========================================
echo.
echo Paper Results:
echo ^| Dataset       ^| RAG-Token ^| RAG-Sequence ^|
echo ^|---------------^|-----------^|--------------|
echo ^| NQ            ^| 44.1      ^| 44.5         ^|
echo ^| TriviaQA      ^| 55.2      ^| 56.8         ^|
echo ^| WebQuestions  ^| 66.1      ^| 68.0         ^|
echo ^| CuratedTrec   ^| 45.5      ^| 45.2         ^|
echo.
echo Our Results (dev sets^):
echo ^| Dataset       ^| RAG-Token ^| RAG-Sequence ^|
echo ^|---------------^|-----------^|--------------|
) > "%SUMMARY_FILE%"

for %%D in (%DATASETS%) do (
    set "DATASET=%%D"
    set "DISPLAY_NAME=%%D"
    if "%%D"=="biencoder-nq-dev" set "DISPLAY_NAME=NQ"
    if "%%D"=="biencoder-trivia-dev" set "DISPLAY_NAME=TriviaQA"
    if "%%D"=="biencoder-webq-dev" set "DISPLAY_NAME=WebQuestions"

    REM Extract EM from metrics files (simplified - actual parsing would be more complex)
    set "SEQ_EM=N/A"
    set "TOKEN_EM=N/A"

    echo ^| !DISPLAY_NAME!            ^| !TOKEN_EM!      ^| !SEQ_EM!          ^| >> "%SUMMARY_FILE%"
)

(
echo.
echo Note: Our results use dev sets; paper uses test sets (not publicly available^)
echo.
echo Generated: %date% %time%
) >> "%SUMMARY_FILE%"

type "%SUMMARY_FILE%"
echo.
echo Summary saved to: %SUMMARY_FILE%

REM ============================================================================
REM Completion
REM ============================================================================

echo.
echo ========================================================================
echo PHASE A COMPLETE
echo ========================================================================
echo.
echo Results saved to: %RESULTS_DIR%
echo.
echo Next steps:
echo 1. Review results in %RESULTS_DIR%\table1_summary.txt
echo 2. Analyze detailed results in timestamped directories
echo.

endlocal
exit /b 0
