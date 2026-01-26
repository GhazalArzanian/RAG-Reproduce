# Local helper files

This folder keeps environment setup and demo scripts separate from the upstream repo.

## Layout

- config/ : shared environment defaults and `experiment.env`
- setup/ : virtualenv setup
- demo/ : quick RAG smoke test
- download/ : wiki_dpr and DPR eval downloads
- data/ : DPR parsing + custom knowledge dataset tools
- eval/ : evaluation runners
- finetune/ : finetuning + checkpoint consolidation
- hf_cache/, datasets_cache/, venv/ : local caches and venv

## Setup (macOS)

1. Create the venv and install dependencies:
   ./extensions/local/setup/setup_env.sh
2. Activate the environment:
   source ./extensions/local/venv/bin/activate
3. (Optional) keep Hugging Face caches in this folder (defaults are set in `extensions/local/config/env.sh`):
   export HF_HOME="$PWD/extensions/local/hf_cache"
   export HF_DATASETS_CACHE="$PWD/extensions/local/datasets_cache"

## experiment.env

Edit `extensions/local/config/experiment.env` to set common paths once, then load it:
source ./extensions/local/config/experiment.env
Defaults (e.g., `DPR_DATASET_NAME`, `DPR_DATA_DIR`) are set in `extensions/local/config/env.sh`, so most scripts work without extra exports.
Cache selection prefers non-empty local caches; if local caches are empty, it falls back to `~/.cache/huggingface` automatically.

## Quick RAG demo

Run the Hugging Face snippet with a dummy dataset to avoid the full index download:
python ./extensions/local/demo/run_rag_demo.py
or:
./extensions/local/demo/run_rag_demo.sh

## What to run, in order (recommended)

1. Full wiki_dpr index (large, tens of GB):

./extensions/local/download/download_wiki_dpr.sh --index_name exact
# or smaller:
# ./extensions/local/download/download_wiki_dpr.sh --index_name compressed

2. Prepare DPR evaluation data (download + parse):

./extensions/local/data/prepare_dpr_eval.sh --name biencoder-nq-dev
# list all known names:
# ./extensions/local/download/download_dpr_eval.sh --list
Defaults are controlled by `DPR_DATASET_NAME` and `DPR_DATA_DIR` in `extensions/local/config/env.sh`.

3. Run retrieval eval (uses default paths under extensions/local/data/dpr_data):

./extensions/local/eval/run_eval_retrieval.sh

To use a different DPR dataset, set `DPR_DATASET_NAME` (or edit `extensions/local/config/experiment.env`) and rerun steps 2-3.

## Experiment runners (from README)

All scripts set the OpenMP/MPS environment flags and use `extensions/local/venv` if present.

Finetune:
DATA_DIR=/path/to/data OUTPUT_DIR=/path/to/out ./extensions/local/finetune/run_finetune_rag.sh

End-to-end evaluation:
EVAL_SET=/path/to/test.source \
GOLD_DATA_PATH=/path/to/gold_data \
PREDICTIONS_PATH=/path/to/e2e_preds.txt \
./extensions/local/eval/run_eval_e2e.sh

Consolidate a checkpoint:
MODEL_TYPE=rag_sequence \
DEST=/path/to/checkpoint \
GENERATOR_NAME_OR_PATH=facebook/bart-large-cnn \
QUESTION_ENCODER_NAME_OR_PATH=facebook/dpr-question_encoder-single-nq-base \
./extensions/local/finetune/run_consolidate_checkpoint.sh

Use your own knowledge dataset:
CSV_PATH=/path/to/my_csv.tsv \
OUTPUT_DIR=/path/to/my_knowledge_dataset \
./extensions/local/data/run_use_own_knowledge_dataset.sh

## Evaluation data sources

- Retrieval eval data is from the DPR retriever bucket (same URLs referenced in README.md). The downloader uses those URLs by name; you can
  also use --url for any direct file.
- End-to-end eval needs a QA dataset you provide in the expected format (qa or ans). If you want, I can add a small converter for a specific
  dataset (NQ, TriviaQA, etc.) once you pick one.

Retrieval evaluation (precision@k) uses DPR evaluation data. The README points to:
https://github.com/facebookresearch/DPR/blob/master/data/download_data.py#L39-L45

Downloader helper (recommended):
./extensions/local/download/download_dpr_eval.sh --name biencoder-nq-dev

Known dataset names:
biencoder-nq-{train,dev,test}, biencoder-trivia-{train,dev},
biencoder-webq-{train,dev}, biencoder-curated-{train,dev}
List them:
./extensions/local/download/download_dpr_eval.sh --list

Downloads are saved under `extensions/local/data/dpr_data/` by default.

Manual download example (Natural Questions dev split):
curl -L -o biencoder-nq-dev.json.gz \
  https://dl.fbaipublicfiles.com/dpr/data/retriever/biencoder-nq-dev.json.gz
gzip -d biencoder-nq-dev.json.gz

Then parse it into `evaluation_set` and `gold_data_path`:
SRC_PATH=./extensions/local/data/dpr_data/biencoder-nq-dev.json \
EVAL_SET=./extensions/local/data/dpr_data/biencoder-nq-dev.questions \
GOLD_DATA_PATH=./extensions/local/data/dpr_data/biencoder-nq-dev.pages \
./extensions/local/data/run_parse_dpr.sh

End-to-end evaluation expects your own QA dataset formatted as:
- `qa` mode: "question<TAB>['answer1','answer2',...]"
- `ans` mode: one answer per line (matching `evaluation_set` lines)

## Additional resources for full experiments

- Retrieval uses the "wiki_dpr" dataset and FAISS index by default (when
  use_dummy_dataset is false). Expect a large download (tens of GB) via the
  Hugging Face datasets cache.
- The `wiki_dpr` dataset relies on dataset scripts; pin `datasets<4.0.0` to
  avoid the "Dataset scripts are no longer supported" error.
- Fine-tuning expects a data directory with:
  train.source, train.target, val.source, val.target, test.source, test.target.
  See README.md for details.
- If faiss-cpu fails to install via pip on Apple Silicon, install it with conda
  (conda install -c conda-forge faiss-cpu) or use a compatible wheel if
  available.

## Notes

- The repo README mentions pytorch-lightning==1.3.1, but requirements.txt allows
  1.5.10-1.6.0. If you need exact reproduction, pin the version to match the
  original study.
- If you see OpenMP "libomp.dylib already initialized" crashes, set
  `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1` before running. The local
  scripts already set these.
- If `datasets<4.0.0` won't install on Python 3.13, use Python 3.11 for the
  venv.
