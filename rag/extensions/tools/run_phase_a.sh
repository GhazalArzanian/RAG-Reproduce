#!/usr/bin/env bash
# Phase A: Open-Domain QA Evaluation
# Full reproduction of Table 1 from the RAG paper
#
# This script evaluates both RAG-Sequence and RAG-Token models on all 4 QA datasets:
# - Natural Questions (NQ)
# - TriviaQA
# - WebQuestions
# - CuratedTrec
#
# Prerequisites:
# 1. Modal setup complete (modal run extensions/modal/modal_rag_eval.py::setup_all)
# 2. DPR evaluation data prepared for all datasets
#
# Usage:
#   ./extensions/tools/run_phase_a.sh                    # Run all evaluations (full dataset)
#   ./extensions/tools/run_phase_a.sh --num-files 10     # Run with subset for testing
#   ./extensions/tools/run_phase_a.sh --prepare          # Prepare data only (no Modal runs)
#   ./extensions/tools/run_phase_a.sh --download         # Download results only
#   ./extensions/tools/run_phase_a.sh --local            # Run local smoke evaluation on test-100 sets
#
# Budget:
#   Full dataset: ~$12-15 for all 8 evaluations (6 with 3 datasets)
#   Subset (--num-files 10): ~$1-2 for all evaluations

set -euo pipefail

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
EXT_DIR="${ROOT_DIR}/extensions"
cd "${ROOT_DIR}"

# Source environment
if [[ -f "${EXT_DIR}/local/config/env.sh" ]]; then
    source "${EXT_DIR}/local/config/env.sh"
fi

# Configuration
MODELS=("facebook/rag-sequence-nq" "facebook/rag-token-nq")
DATASETS=("biencoder-nq-dev" "biencoder-trivia-dev" "biencoder-webq-dev")
RESULTS_DIR="${EXT_DIR}/results/phase_a"
DPR_DATA_DIR="${DPR_DATA_DIR:-${EXT_DIR}/local/data/dpr_data}"

# Function to get display name for dataset
get_dataset_display_name() {
    case "$1" in
        biencoder-nq-dev) echo "NQ" ;;
        biencoder-trivia-dev) echo "TriviaQA" ;;
        biencoder-webq-dev) echo "WebQuestions" ;;
        biencoder-curated-dev) echo "CuratedTrec" ;;
        *) echo "$1" ;;
    esac
}

# Find the latest local run directory for a model/dataset/eval_type
find_latest_run_dir() {
    local model_short="$1"
    local dataset="$2"
    local pattern="${RESULTS_DIR}/[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]_${model_short}_${dataset}_e2e"
    local latest
    latest=$(ls -1d ${pattern} 2>/dev/null | sort | tail -n 1 || true)
    if [[ -n "${latest}" && -f "${latest}/metrics.json" ]]; then
        echo "${latest}"
    fi
}

get_em_from_metrics() {
    local metrics_file="$1"
    python -c 'import json,sys; data=json.load(open(sys.argv[1])); val=data.get("metrics", {}).get("exact_match"); print("N/A" if val is None else f"{val:.1f}")' "${metrics_file}"
}

# Parse arguments
PREPARE_ONLY=0
DOWNLOAD_ONLY=0
LOCAL_ONLY=0
SKIP_EXISTING=1
NUM_FILES=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prepare)
            PREPARE_ONLY=1
            shift
            ;;
        --download)
            DOWNLOAD_ONLY=1
            shift
            ;;
        --local)
            LOCAL_ONLY=1
            shift
            ;;
        --force)
            SKIP_EXISTING=0
            shift
            ;;
        --num-files)
            NUM_FILES="$2"
            shift 2
            ;;
        --help|-h)
            echo "Phase A: Open-Domain QA Evaluation"
            echo ""
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --prepare      Prepare data only (no Modal runs)"
            echo "  --download     Download results only"
            echo "  --local        Run local smoke evaluation on test-100 sets"
            echo "  --force        Re-run even if results exist"
            echo "  --num-files N  Use subset of N Arrow files for testing (e.g., 10)"
            echo "  --help         Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Create results directory
mkdir -p "${RESULTS_DIR}"

echo "========================================================================"
echo "PHASE A: Open-Domain QA Evaluation (RAG Paper Table 1)"
echo "========================================================================"
echo ""
echo "Models: ${MODELS[*]}"
echo "Datasets: ${DATASETS[*]}"
echo "Results directory: ${RESULTS_DIR}"
if [[ -n "${NUM_FILES}" ]]; then
    echo "SUBSET MODE: Using ${NUM_FILES} of 161 Arrow files (~$((NUM_FILES * 130000)) passages)"
fi
echo ""

# ============================================================================
# Step 1: Data Preparation
# ============================================================================

prepare_data() {
    echo "========================================================================"
    echo "Step 1: Preparing DPR evaluation data"
    echo "========================================================================"
    echo ""

    for DATASET in "${DATASETS[@]}"; do
        echo "--- Processing ${DATASET} ---"

        # Check if files already exist
        QUESTIONS_FILE="${DPR_DATA_DIR}/${DATASET}.questions"
        PAGES_FILE="${DPR_DATA_DIR}/${DATASET}.pages"
        ANSWERS_FILE="${DPR_DATA_DIR}/${DATASET}.answers_qa"

        if [[ -f "${QUESTIONS_FILE}" && -f "${PAGES_FILE}" && -f "${ANSWERS_FILE}" ]]; then
            echo "  Files already exist, skipping..."
            echo "    - ${QUESTIONS_FILE}"
            echo "    - ${PAGES_FILE}"
            echo "    - ${ANSWERS_FILE}"
        else
            echo "  Downloading and preparing data..."

            # Download DPR data
            "${EXT_DIR}/local/download/download_dpr_eval.sh" --name "${DATASET}"

            # Prepare .questions and .pages files
            "${EXT_DIR}/local/data/prepare_dpr_eval.sh" --name "${DATASET}"

            # Create .answers_qa file
            "${EXT_DIR}/local/data/create_answer_files.sh" --name "${DATASET}"
        fi
        echo ""
    done

    # Upload to Modal
    echo "Uploading data to Modal volume..."
    modal run extensions/modal/modal_rag_eval.py::setup_dpr_data
    echo ""
    echo "Data preparation complete!"
}

# ============================================================================
# Step 2: Run Evaluations
# ============================================================================

run_evaluations() {
    echo "========================================================================"
    if [[ -n "${NUM_FILES}" ]]; then
        echo "Step 2: Running E2E evaluations on Modal (SUBSET MODE: ${NUM_FILES} files)"
    else
        echo "Step 2: Running E2E evaluations on Modal (FULL DATASET)"
    fi
    echo "========================================================================"
    echo ""

    TOTAL_RUNS=$((${#MODELS[@]} * ${#DATASETS[@]}))
    CURRENT_RUN=0

    for MODEL in "${MODELS[@]}"; do
        MODEL_SHORT="${MODEL#facebook/}"

        for DATASET in "${DATASETS[@]}"; do
            CURRENT_RUN=$((CURRENT_RUN + 1))
            DATASET_DISPLAY_NAME="$(get_dataset_display_name "$DATASET")"

            echo "--- Run ${CURRENT_RUN}/${TOTAL_RUNS}: ${MODEL_SHORT} on ${DATASET_DISPLAY_NAME} ---"

            # Check if already completed (using latest local run directory)
            LATEST_RUN_DIR="$(find_latest_run_dir "${MODEL_SHORT}" "${DATASET}")"
            if [[ "${SKIP_EXISTING}" -eq 1 && -n "${LATEST_RUN_DIR}" ]]; then
                echo "  Results already exist at ${LATEST_RUN_DIR}, skipping..."
                echo ""
                continue
            fi

            echo "  Starting evaluation..."

            # Run Modal evaluation (with optional subset mode)
            if [[ -n "${NUM_FILES}" ]]; then
                modal run extensions/modal/modal_rag_eval.py::run_e2e \
                    --model "${MODEL}" \
                    --dataset "${DATASET}" \
                    --num-files "${NUM_FILES}"
            else
                modal run extensions/modal/modal_rag_eval.py::run_e2e \
                    --model "${MODEL}" \
                    --dataset "${DATASET}"
            fi

            echo "  Completed!"
            echo ""
        done
    done

    echo "All evaluations complete!"
}

# ============================================================================
# Step 2b: Local Smoke Evaluations
# ============================================================================

run_local_evaluations() {
    LOCAL_RESULTS_DIR="${EXT_DIR}/results/phase_a_local"
    PREDICTIONS_DIR="${EXT_DIR}/results/predictions"
    mkdir -p "${LOCAL_RESULTS_DIR}"
    mkdir -p "${PREDICTIONS_DIR}"

    echo "========================================================================"
    echo "LOCAL PHASE A: Smoke Evaluation (test-100 datasets)"
    echo "========================================================================"
    echo ""
    echo "Models: ${MODELS[*]}"
    echo "Datasets: ${DATASETS[*]}"
    echo "Results directory: ${LOCAL_RESULTS_DIR}"
    echo ""
    echo "Note: Results will be very low if using the dummy wiki_dpr cache."
    echo ""

    for MODEL in "${MODELS[@]}"; do
        MODEL_SHORT="${MODEL#facebook/}"

        for DATASET in "${DATASETS[@]}"; do
            LOCAL_DATASET="test-100-${DATASET}"
            DATASET_DISPLAY_NAME="$(get_dataset_display_name "$DATASET")"
            RUN_LOG="${LOCAL_RESULTS_DIR}/${MODEL_SHORT}_${LOCAL_DATASET}_e2e.log"
            RUN_LOG_RETRIEVAL="${LOCAL_RESULTS_DIR}/${MODEL_SHORT}_${LOCAL_DATASET}_retrieval.log"
            LOCAL_PREDICTIONS="${LOCAL_RESULTS_DIR}/${MODEL_SHORT}_${LOCAL_DATASET}_e2e_predictions.txt"
            LOCAL_QA="${LOCAL_RESULTS_DIR}/${MODEL_SHORT}_${LOCAL_DATASET}_qa.tsv"
            LOCAL_QA_GOLD="${LOCAL_RESULTS_DIR}/${MODEL_SHORT}_${LOCAL_DATASET}_qa_gold.tsv"
            LOCAL_RETRIEVAL_PREDICTIONS="${LOCAL_RESULTS_DIR}/${MODEL_SHORT}_${LOCAL_DATASET}_retrieval_predictions.txt"
            LOCAL_QP="${LOCAL_RESULTS_DIR}/${MODEL_SHORT}_${LOCAL_DATASET}_retrieval_qp.tsv"
            LOCAL_QP_GOLD="${LOCAL_RESULTS_DIR}/${MODEL_SHORT}_${LOCAL_DATASET}_retrieval_qp_gold.tsv"
            QUESTIONS_FILE="${EXT_DIR}/local/data/dpr_data/test_subset/${LOCAL_DATASET}.questions"
            GOLD_FILE="${EXT_DIR}/local/data/dpr_data/test_subset/${LOCAL_DATASET}.answers_qa"
            GOLD_PAGES_FILE="${EXT_DIR}/local/data/dpr_data/test_subset/${LOCAL_DATASET}.pages"

            echo "--- ${MODEL_SHORT} on ${DATASET_DISPLAY_NAME} (${LOCAL_DATASET}) ---"
            rm -f "${PREDICTIONS_DIR}/predictions_e2e_local.txt"
            RAG_PREDICTIONS_DIR="${PREDICTIONS_DIR}" python "${EXT_DIR}/tools/run_eval.py" \
                --env local \
                --eval-mode e2e \
                --model "${MODEL}" \
                --dataset "${LOCAL_DATASET}" | tee "${RUN_LOG}"
            if [[ -f "${PREDICTIONS_DIR}/predictions_e2e_local.txt" ]]; then
                cp "${PREDICTIONS_DIR}/predictions_e2e_local.txt" "${LOCAL_PREDICTIONS}"
                if [[ -f "${QUESTIONS_FILE}" ]]; then
                    paste -d $'\t' "${QUESTIONS_FILE}" "${LOCAL_PREDICTIONS}" > "${LOCAL_QA}"
                    if [[ -f "${GOLD_FILE}" ]]; then
                        paste -d $'\t' "${QUESTIONS_FILE}" "${LOCAL_PREDICTIONS}" <(cut -f2- "${GOLD_FILE}") > "${LOCAL_QA_GOLD}"
                    fi
                fi
            fi

            rm -f "${PREDICTIONS_DIR}/predictions_retrieval_local.txt"
            RAG_PREDICTIONS_DIR="${PREDICTIONS_DIR}" python "${EXT_DIR}/tools/run_eval.py" \
                --env local \
                --eval-mode retrieval \
                --model "${MODEL}" \
                --dataset "${LOCAL_DATASET}" | tee "${RUN_LOG_RETRIEVAL}"
            if [[ -f "${PREDICTIONS_DIR}/predictions_retrieval_local.txt" ]]; then
                cp "${PREDICTIONS_DIR}/predictions_retrieval_local.txt" "${LOCAL_RETRIEVAL_PREDICTIONS}"
                if [[ -f "${QUESTIONS_FILE}" ]]; then
                    paste -d $'\t' "${QUESTIONS_FILE}" "${LOCAL_RETRIEVAL_PREDICTIONS}" > "${LOCAL_QP}"
                    if [[ -f "${GOLD_PAGES_FILE}" ]]; then
                        paste -d $'\t' "${QUESTIONS_FILE}" "${LOCAL_RETRIEVAL_PREDICTIONS}" "${GOLD_PAGES_FILE}" > "${LOCAL_QP_GOLD}"
                    fi
                fi
            fi
            echo ""
        done
    done
}

# ============================================================================
# Step 3: Download Results
# ============================================================================

download_results() {
    echo "========================================================================"
    echo "Step 3: Downloading results from Modal"
    echo "========================================================================"
    echo ""

    # List available results
    echo "Available results on Modal:"
    modal volume ls evaluation-results / 2>/dev/null || echo "  (none found)"
    echo ""

    # Download all results
    echo "Downloading to ${RESULTS_DIR}..."
    modal volume get evaluation-results / "${RESULTS_DIR}/" 2>/dev/null || true

    echo ""
    echo "Downloaded files:"
    ls -la "${RESULTS_DIR}/"
}

# ============================================================================
# Step 4: Generate Summary
# ============================================================================

generate_summary() {
    echo "========================================================================"
    echo "Step 4: Generating results summary"
    echo "========================================================================"
    echo ""

    SUMMARY_FILE="${RESULTS_DIR}/table1_summary.txt"

    {
        echo "Table 1: Open-Domain QA (Exact Match %)"
        echo "========================================"
        echo ""
        echo "Paper Results:"
        echo "| Dataset       | RAG-Token | RAG-Sequence |"
        echo "|---------------|-----------|--------------|"
        echo "| NQ            | 44.1      | 44.5         |"
        echo "| TriviaQA      | 55.2      | 56.8         |"
        echo "| WebQuestions  | 66.1      | 68.0         |"
        echo "| CuratedTrec   | 45.5      | 45.2         |"
        echo ""
        echo "Our Results (dev sets):"
        echo "| Dataset       | RAG-Token | RAG-Sequence |"
        echo "|---------------|-----------|--------------|"

        for DATASET in "${DATASETS[@]}"; do
            DISPLAY_NAME="$(get_dataset_display_name "$DATASET")"

            # Extract EM from latest metrics.json
            SEQ_EM="N/A"
            TOKEN_EM="N/A"

            SEQ_RUN_DIR="$(find_latest_run_dir "rag-sequence-nq" "${DATASET}")"
            if [[ -n "${SEQ_RUN_DIR}" ]]; then
                SEQ_EM="$(get_em_from_metrics "${SEQ_RUN_DIR}/metrics.json")"
            fi

            TOKEN_RUN_DIR="$(find_latest_run_dir "rag-token-nq" "${DATASET}")"
            if [[ -n "${TOKEN_RUN_DIR}" ]]; then
                TOKEN_EM="$(get_em_from_metrics "${TOKEN_RUN_DIR}/metrics.json")"
            fi

            printf "| %-13s | %-9s | %-12s |\n" "${DISPLAY_NAME}" "${TOKEN_EM}" "${SEQ_EM}"
        done

        echo ""
        echo "Note: Our results use dev sets; paper uses test sets (not publicly available)"
        echo ""
        echo "Generated: $(date)"
    } > "${SUMMARY_FILE}"

    cat "${SUMMARY_FILE}"
    echo ""
    echo "Summary saved to: ${SUMMARY_FILE}"
}

# ============================================================================
# Main Execution
# ============================================================================

if [[ "${DOWNLOAD_ONLY}" -eq 1 ]]; then
    download_results
    generate_summary
    exit 0
fi

if [[ "${LOCAL_ONLY}" -eq 1 ]]; then
    run_local_evaluations
    exit 0
fi

if [[ "${PREPARE_ONLY}" -eq 1 ]]; then
    prepare_data
    exit 0
fi

# Full execution
prepare_data
run_evaluations
download_results
generate_summary

echo ""
echo "========================================================================"
echo "PHASE A COMPLETE"
echo "========================================================================"
echo ""
echo "Results saved to: ${RESULTS_DIR}"
echo ""
echo "Next steps:"
echo "1. Review results in ${RESULTS_DIR}/table1_summary.txt"
echo "2. Run: python extensions/tools/parse_results.py to generate JSON"
echo "3. Run: python extensions/tools/plot_results.py to generate comparison plots"
