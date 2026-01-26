#!/usr/bin/env python3
"""
Modal RAG Evaluation - Optimized cloud execution for full 21M-passage wiki_dpr dataset

This script provides an optimized RAG evaluation system on Modal's cloud platform with:
- Cached dataset loading (saves 12-18 min per evaluation)
- Prebuilt compressed FAISS index (no manual index build)
- Structured results management (timestamped directories with metadata)
- FP16 inference support (faster generation)
- Upload verification (data integrity checks)
- Subset mode for testing (use --num-files to load partial dataset)

Usage:
    # One-time setup (includes dataset caching)
    modal run extensions/modal/modal_rag_eval.py::setup_all

    # Run retrieval evaluation (full dataset)
    modal run extensions/modal/modal_rag_eval.py::run_retrieval --model facebook/rag-sequence-nq --dataset biencoder-nq-dev --k 1

    # Run retrieval evaluation (subset for testing)
    modal run extensions/modal/modal_rag_eval.py::run_retrieval --model facebook/rag-sequence-nq --dataset biencoder-nq-dev --k 1 --num-files 10

    # Run E2E evaluation (full dataset, recommended with FP16 and batch_size=16)
    modal run extensions/modal/modal_rag_eval.py::run_e2e --model facebook/rag-sequence-nq --dataset biencoder-nq-dev

    # Run E2E evaluation (subset for testing)
    modal run extensions/modal/modal_rag_eval.py::run_e2e --model facebook/rag-sequence-nq --dataset biencoder-nq-dev --num-files 10

    # Clean up old results (keep latest 10 per model+dataset)
    modal run extensions/modal/modal_rag_eval.py::cleanup_results --keep-latest 10

    # Download results
    modal volume get evaluation-results /results/ ./extensions/results/

Performance:
    Full dataset:
        Phase A (6 evaluations): ~30-60 min, ~$3-5 (reduced from 120-180 min, $6-9)
    Subset mode (--num-files 10):
        Retrieval: ~2-3 min, ~$0.10 per run
        E2E: ~3-5 min, ~$0.20 per run
        Use for testing before running full Phase A
"""

import os
import re
import string
import time
import gc
from collections import Counter
from pathlib import Path
from typing import List, Dict

import modal

# ============================================================================
# Modal App Definition with Volumes
# ============================================================================

app = modal.App("rag-evaluation")

# Define volumes for persistent storage
wiki_dpr_volume = modal.Volume.from_name("wiki-dpr-dataset", create_if_missing=True)
faiss_index_volume = modal.Volume.from_name("faiss-index-cache", create_if_missing=True)
hf_model_volume = modal.Volume.from_name("hf-model-cache", create_if_missing=True)
results_volume = modal.Volume.from_name("evaluation-results", create_if_missing=True)
dpr_data_volume = modal.Volume.from_name("dpr-evaluation-data", create_if_missing=True)

# Define Modal image with dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install([
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "datasets==3.6.0",  # Pin to 3.x for trust_remote_code support
        "faiss-cpu>=1.7.4",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "tqdm>=4.65.0",
        "pyarrow>=14.0.0",
    ])
    .env({
        "HF_HOME": "/models",
        "HF_DATASETS_CACHE": "/data",
        "TRANSFORMERS_CACHE": "/models/transformers",
    })
)

# ============================================================================
# Model Type Detection
# ============================================================================

def infer_model_type(model_name_or_path: str) -> str:
    """
    Infer RAG model type from model name.
    Based on eval_rag.py:26-33.

    Returns:
        "rag_token", "rag_sequence", or "bart"
    """
    if "token" in model_name_or_path.lower():
        return "rag_token"
    if "sequence" in model_name_or_path.lower():
        return "rag_sequence"
    if "bart" in model_name_or_path.lower():
        return "bart"
    return "rag_sequence"  # Default fallback


# ============================================================================
# Scoring Functions (from utils_rag.py)
# ============================================================================

def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction: str, ground_truth: str) -> float:
    """Calculate F1 score between prediction and ground truth."""
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def exact_match_score(prediction: str, ground_truth: str) -> bool:
    """Check if prediction exactly matches ground truth after normalization."""
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def metric_max_over_ground_truths(metric_fn, prediction: str, ground_truths: List[str]):
    """Calculate metric over all ground truths and return the maximum."""
    return max(metric_fn(prediction, gt) for gt in ground_truths)


# ============================================================================
# Setup Functions (One-Time)
# ============================================================================

def compute_file_hash(file_path):
    """Compute SHA-256 hash of file for integrity verification."""
    import hashlib
    from pathlib import Path

    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096 * 1024), b""):  # 4MB chunks
            sha256.update(chunk)
    return sha256.hexdigest()


INDEX_PATH_FILENAME = "wiki_dpr_compressed.faiss.path"
WIKI_DPR_CONFIG_PREFIX = "psgs_w100.nq.compressed"
EXPECTED_WIKI_DPR_ARROW_FILES = 161
EXPECTED_NUM_PASSAGES = 21015324  # From paper
PASSAGE_COUNT_TOLERANCE = 1000  # Allow small upstream dataset size drift


def find_wiki_dpr_config_dirs(cache_dir: Path) -> List[Path]:
    """Find cached wiki_dpr config directories (including fingerprinted variants)."""
    root = cache_dir / "facebook___wiki_dpr"
    if not root.exists():
        return []
    return sorted(root.glob(f"{WIKI_DPR_CONFIG_PREFIX}*"))


def select_wiki_dpr_cache_dir(cache_dir: Path) -> Path | None:
    """Choose the config dir with the most Arrow files."""
    best_dir = None
    best_count = 0
    for config_dir in find_wiki_dpr_config_dirs(cache_dir):
        count = len(list(config_dir.glob("0.0.0/*/wiki_dpr-train-*.arrow")))
        if count > best_count:
            best_count = count
            best_dir = config_dir
    return best_dir


def find_wiki_dpr_arrow_files(cache_dir: Path) -> List[Path]:
    """Return Arrow files from the best available config cache dir."""
    config_dir = select_wiki_dpr_cache_dir(cache_dir)
    if config_dir is None:
        return []
    files = list(config_dir.glob("0.0.0/*/wiki_dpr-train-*.arrow"))
    return sorted(files)


def resolve_prebuilt_faiss_index_path(cache_dir: Path) -> Path:
    """Locate the prebuilt compressed FAISS index path in the dataset cache."""
    path_file = cache_dir / INDEX_PATH_FILENAME
    if path_file.exists():
        cached = Path(path_file.read_text().strip())
        if cached.exists():
            return cached

    search_roots = find_wiki_dpr_config_dirs(cache_dir)
    if not search_roots:
        raise FileNotFoundError(
            "Compressed wiki_dpr cache not found. Run setup_wiki_dpr_dataset() first."
        )

    candidates = []
    for root in search_roots:
        candidates.extend(root.rglob("*.faiss"))
    if not candidates:
        raise FileNotFoundError(
            "Prebuilt FAISS index not found in cache. Re-run setup_wiki_dpr_dataset()."
        )

    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    index_path = candidates[0]
    path_file.write_text(str(index_path))
    return index_path


def read_volume_file_bytes(volume, path: str) -> bytes:
    """Read a Modal volume file and return raw bytes."""
    content = volume.read_file(path)
    if isinstance(content, (bytes, bytearray)):
        return bytes(content)
    return b"".join(content)


def find_faiss_in_hf_cache(hf_home: Path) -> Path | None:
    """Locate FAISS index in HF hub cache."""
    hub_root = hf_home / "hub" / "datasets--facebook--wiki_dpr"
    if not hub_root.exists():
        return None

    candidates = list(hub_root.rglob("*.faiss"))
    if not candidates:
        return None

    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    return candidates[0]


def download_faiss_index_to_data(cache_dir: Path, arrow_files: List[Path]) -> Path:
    """Download the FAISS index file directly into the /data cache."""
    if not arrow_files:
        raise FileNotFoundError("Arrow files missing; cannot place FAISS index.")

    try:
        from huggingface_hub import hf_hub_download
    except Exception as e:
        raise RuntimeError(f"huggingface_hub is required to download index: {e}")

    target_dir = arrow_files[0].parent
    target_dir.mkdir(parents=True, exist_ok=True)

    index_relpath = "index/psgs_w100.nq.IVF4096_HNSW128_PQ128-IP-train.faiss"
    index_path = hf_hub_download(
        repo_id="facebook/wiki_dpr",
        repo_type="dataset",
        filename=index_relpath,
        local_dir=str(target_dir),
        local_dir_use_symlinks=False,
    )

    index_path = Path(index_path)
    (cache_dir / INDEX_PATH_FILENAME).write_text(str(index_path))
    return index_path


def ensure_faiss_in_data_cache(cache_dir: Path, arrow_files: List[Path]) -> Path | None:
    """Ensure the FAISS index exists in /data by copying from HF cache if needed."""
    if not arrow_files:
        return None

    # First try to resolve existing index in /data
    try:
        return resolve_prebuilt_faiss_index_path(cache_dir)
    except FileNotFoundError:
        pass

    arrow_parent = arrow_files[0].parent
    index_src = find_faiss_in_hf_cache(Path("/models"))
    if index_src is None:
        print("⚠️  FAISS index not found in HF cache; downloading index only...")
        return download_faiss_index_to_data(cache_dir, arrow_files)

    import shutil

    arrow_parent.mkdir(parents=True, exist_ok=True)
    dest = arrow_parent / index_src.name
    if dest.exists() and dest.stat().st_size > 0:
        (cache_dir / INDEX_PATH_FILENAME).write_text(str(dest))
        return dest

    shutil.copy2(index_src, dest)
    (cache_dir / INDEX_PATH_FILENAME).write_text(str(dest))
    return dest


def attach_prebuilt_faiss_index(indexed_dataset, cache_dir: Path) -> None:
    """Attach the prebuilt compressed FAISS index to the dataset."""
    try:
        existing = indexed_dataset.list_indexes()
    except Exception:
        existing = []

    if "embeddings" in existing:
        print("✓ FAISS index already attached")
        return

    index_path = resolve_prebuilt_faiss_index_path(cache_dir)
    print(f"Loading pre-built compressed FAISS index from {index_path}...")
    start_time = time.time()
    indexed_dataset.load_faiss_index("embeddings", str(index_path))
    elapsed = time.time() - start_time
    print(f"✓ FAISS index loaded in {elapsed:.1f}s (pre-built compressed)")


@app.local_entrypoint()
def setup_dpr_data(force: bool = False, verify: bool = True):
    """
    Upload DPR evaluation data to Modal volume with optional verification.

    Note: Replaces existing files unless the remote manifest matches and force=False.

    Args:
        force: If True, re-upload even if the remote manifest matches
        verify: If True, compute and save file hashes for integrity checks
    """
    from pathlib import Path
    import json

    print("=" * 80)
    print("SETUP: Uploading DPR evaluation data to Modal volume")
    print("=" * 80)

    local_data_dir = Path("extensions/local/data/dpr_data")

    if not local_data_dir.exists():
        raise FileNotFoundError(
            f"Local DPR data directory not found: {local_data_dir}\n"
            "Please ensure you have the evaluation data in extensions/local/data/dpr_data/"
        )

    # Get list of files to upload
    files = list(local_data_dir.glob("*"))
    files = [f for f in files if f.is_file() and not f.name.startswith(".")]

    if not files:
        raise FileNotFoundError(f"No files found in {local_data_dir}")

    print(f"Found {len(files)} files to upload:")
    for f in files:
        print(f"  - {f.name}")
    print()

    # Compute hashes if verification enabled
    manifest = {}
    if verify:
        print("Computing file hashes for verification...")
        for file_path in files:
            file_hash = compute_file_hash(file_path)
            file_size = file_path.stat().st_size
            manifest[file_path.name] = {
                "hash": file_hash,
                "size": file_size,
                "hash_algorithm": "sha256"
            }
            print(f"  {file_path.name}: {file_hash[:16]}... ({file_size:,} bytes)")
        print()

        # Skip upload if existing manifest matches and not forced
        if not force:
            try:
                remote_manifest = read_volume_file_bytes(dpr_data_volume, "/.manifest.json")
                remote_manifest = json.loads(remote_manifest.decode("utf-8"))
                if remote_manifest == manifest:
                    print("✓ DPR data already up to date; skipping upload.")
                    return {"status": "cached", "files_uploaded": 0, "verified": True}
            except FileNotFoundError:
                pass
            except Exception as e:
                print(f"  Note: Could not read remote manifest ({e})")

    # Remove existing files first (must be done BEFORE batch_upload)
    print("Checking for existing files...")
    try:
        existing_files = list(dpr_data_volume.iterdir("/"))
        if existing_files:
            print(f"Removing {len(existing_files)} existing files...")
            for file_info in existing_files:
                file_name = file_info.path.lstrip("/")
                try:
                    dpr_data_volume.remove_file(f"/{file_name}")
                    print(f"  Removed: {file_name}")
                except Exception as e:
                    print(f"  Warning: Could not remove {file_name}: {e}")
        else:
            print("  No existing files to remove")
    except Exception as e:
        print(f"  Note: Could not check existing files ({e})")
    print()

    # Upload files to volume
    print("Uploading files to Modal volume...")
    with dpr_data_volume.batch_upload() as batch:
        # Upload all files
        for file_path in files:
            remote_path = f"/{file_path.name}"
            batch.put_file(str(file_path), remote_path)
            print(f"  Uploaded: {file_path.name}")

        # Upload manifest if verification enabled
        if manifest:
            manifest_path = local_data_dir / ".manifest.json"
            with open(manifest_path, "w") as f:
                json.dump(manifest, f, indent=2)
            batch.put_file(str(manifest_path), "/.manifest.json")
            print(f"  Uploaded: .manifest.json")

    print()
    print("DPR evaluation data uploaded successfully!")
    print("=" * 80)

    return {"status": "success", "files_uploaded": len(files), "verified": verify}


@app.function(
    image=image,
    volumes={"/dpr_data": dpr_data_volume},
    cpu=2,
    memory=4096,
    timeout=1800,  # 30 min
)
def download_from_huggingface(dataset: str = "all"):
    """Download DPR evaluation datasets from Hugging Face as fallback.

    This function is used when the original DPR downloads fail (HTTP 403 errors).

    Args:
        dataset: Which dataset to download ("nq", "trivia", "webq", "all")

    Returns:
        Dictionary with download results
    """
    import json
    from datasets import load_dataset
    from tqdm import tqdm

    print("=" * 80)
    print("Downloading DPR datasets from Hugging Face")
    print("=" * 80)
    print()

    def convert_nq():
        print("Downloading NQ Open...")
        ds = load_dataset("nq_open", split="validation")
        dpr_data = []
        for ex in tqdm(ds, desc="Converting NQ"):
            dpr_data.append({
                "dataset": "nq_dev_hf",
                "question": ex["question"],
                "answers": ex["answer"],
                "positive_ctxs": [],
                "negative_ctxs": [],
                "hard_negative_ctxs": []
            })

        output = "/dpr_data/biencoder-nq-dev.json"
        with open(output, "w") as f:
            json.dump(dpr_data, f)
        print(f"Saved: {output} ({len(dpr_data)} examples)")
        return len(dpr_data)

    def convert_trivia():
        print("Downloading TriviaQA...")
        ds = load_dataset("trivia_qa", "rc.nocontext", split="validation")
        dpr_data = []
        for ex in tqdm(ds, desc="Converting TriviaQA"):
            answer_data = ex["answer"]
            answers = [answer_data["value"]] + answer_data.get("aliases", [])
            dpr_data.append({
                "dataset": "trivia_dev_hf",
                "question": ex["question"],
                "answers": answers,
                "positive_ctxs": [],
                "negative_ctxs": [],
                "hard_negative_ctxs": []
            })

        output = "/dpr_data/biencoder-trivia-dev.json"
        with open(output, "w") as f:
            json.dump(dpr_data, f)
        print(f"Saved: {output} ({len(dpr_data)} examples)")
        return len(dpr_data)

    def convert_webq():
        print("Downloading Web Questions...")
        ds = load_dataset("web_questions", split="test")
        dpr_data = []
        for ex in tqdm(ds, desc="Converting WebQ"):
            dpr_data.append({
                "dataset": "webq_dev_hf",
                "question": ex["question"],
                "answers": ex["answers"],
                "positive_ctxs": [],
                "negative_ctxs": [],
                "hard_negative_ctxs": []
            })

        output = "/dpr_data/biencoder-webq-dev.json"
        with open(output, "w") as f:
            json.dump(dpr_data, f)
        print(f"Saved: {output} ({len(dpr_data)} examples)")
        return len(dpr_data)

    converters = {
        "nq": convert_nq,
        "trivia": convert_trivia,
        "webq": convert_webq,
    }

    results = {}
    datasets_to_download = ["nq", "trivia", "webq"] if dataset == "all" else [dataset]

    for ds_name in datasets_to_download:
        try:
            print(f"\nProcessing: {ds_name}")
            print("-" * 80)
            count = converters[ds_name]()
            results[ds_name] = {"status": "success", "count": count}
        except Exception as e:
            print(f"Failed to download {ds_name}: {e}")
            results[ds_name] = {"status": "failed", "error": str(e)}

    # Commit volume
    dpr_data_volume.commit()

    print()
    print("=" * 80)
    print("Download complete!")
    print("=" * 80)
    print()
    print("Note: These datasets lack 'positive_ctxs' (gold retrieval contexts).")
    print("  ✓ End-to-end evaluation (E2E) will work")
    print("  ✗ Retrieval-only evaluation will NOT work")

    return results


@app.function(
    image=image,
    volumes={
        "/data": wiki_dpr_volume,
        "/models": hf_model_volume,
    },
    cpu=4,
    memory=8192,
    timeout=21600,  # 6 hours for ~70GB download (compressed config)
)
def setup_wiki_dpr_dataset():
    """
    Download and cache wiki_dpr dataset with pre-built compressed FAISS index.
    One-time setup, takes ~2-3 hours for ~71GB (compressed index + embeddings), costs ~$1-2.
    If already cached, reuses existing data and skips download.
    
    IMPORTANT: Uses 'compressed' config (matches RAG paper methodology).
    - Pre-built FAISS index (IVF4096_HNSW128_PQ128)
    - Memory efficient: ~36GB vs ~85GB for 'exact'
    - No manual index building required
    """
    import datasets

    print("=" * 80)
    print("SETUP: Downloading wiki_dpr dataset to persistent volume")
    print("=" * 80)
    print("This is a one-time operation that will cache the dataset for future runs.")
    print(f"Dataset config: psgs_w100.nq.compressed (pre-built FAISS index)")
    print(f"Dataset size: ~71GB passages + embeddings + compressed index")
    print(f"Index type: IVF4096_HNSW128_PQ128 (matches RAG paper)")
    print()

    cache_dir = Path("/data")
    cache_dir.mkdir(parents=True, exist_ok=True)
    arrow_files = find_wiki_dpr_arrow_files(cache_dir)
    has_full_cache = len(arrow_files) >= EXPECTED_WIKI_DPR_ARROW_FILES
    index_path = None

    if has_full_cache:
        index_path = ensure_faiss_in_data_cache(cache_dir, arrow_files)

    if has_full_cache and index_path is not None:
        print("✓ wiki_dpr cache already present; skipping download.")
        print(f"Arrow files: {len(arrow_files)}")
        print(f"Index cached at: {index_path}")
        return {
            "status": "cached",
            "num_passages": EXPECTED_NUM_PASSAGES,
            "index_path": str(index_path),
        }
    if has_full_cache and index_path is None:
        raise FileNotFoundError(
            "Arrow files found but FAISS index missing after cache checks. "
            "Ensure HF cache is available or download the index file."
        )

    def load_dataset_with_index():
        return datasets.load_dataset(
            "facebook/wiki_dpr",
            "psgs_w100.nq.compressed",  # Use compressed pre-built index (paper default)
            split="train",
            cache_dir=str(cache_dir),
            trust_remote_code=True,
            with_embeddings=True,
            with_index=True,
            index_name="compressed",
            download_mode=datasets.DownloadMode.REUSE_DATASET_IF_EXISTS,
        )

    # Load dataset from HuggingFace Hub with pre-built compressed index
    print("Loading wiki_dpr dataset from HuggingFace Hub...")
    start_time = time.time()

    try:
        dataset = load_dataset_with_index()
    except FileNotFoundError as e:
        missing = getattr(e, "filename", None)
        if missing and str(missing).startswith(str(cache_dir)):
            Path(missing).parent.mkdir(parents=True, exist_ok=True)
            dataset = load_dataset_with_index()
        else:
            raise

    elapsed = time.time() - start_time
    print(f"Dataset loaded successfully in {elapsed:.1f} seconds")
    print(f"Total passages: {len(dataset):,}")
    print(f"Dataset cached at: /data/wiki_dpr/")
    index_path = ensure_faiss_in_data_cache(cache_dir, find_wiki_dpr_arrow_files(cache_dir))
    if index_path:
        print(f"Index cached at: {index_path}")
    else:
        print("⚠️  Index not found after download; check dataset cache.")
    print()

    # Commit volume to persist changes
    print("Committing volume changes...")
    wiki_dpr_volume.commit()
    print("Setup complete!")
    print("=" * 80)

    return {"status": "success", "num_passages": len(dataset), "time_seconds": elapsed}


@app.function(
    image=image,
    volumes={"/data": wiki_dpr_volume},
    cpu=4,
    memory=16384,
    timeout=1800,  # 30 minutes
)
def prepare_concatenated_dataset():
    """
    One-time concatenation of 161 Arrow files into single cached dataset.
    Saves ~12-18 minutes per evaluation run.
    Runtime: ~15-20 minutes one-time cost.
    """
    import datasets
    from pathlib import Path
    import time

    cache_dir = Path("/data")
    concatenated_path = cache_dir / "wiki_dpr_concatenated"

    # Idempotency check
    if concatenated_path.exists():
        print(f"✓ Concatenated dataset already exists at {concatenated_path}")
        ds = datasets.load_from_disk(str(concatenated_path))
        print(f"✓ Loaded {len(ds):,} passages")
        return {"status": "cached", "num_passages": len(ds)}

    # Load and concatenate Arrow files
    arrow_files = find_wiki_dpr_arrow_files(cache_dir)

    if not arrow_files:
        raise FileNotFoundError(
            "No Arrow files found. Run setup_wiki_dpr_dataset() first."
        )
    if len(arrow_files) < EXPECTED_WIKI_DPR_ARROW_FILES:
        print(f"⚠️  Found only {len(arrow_files)} Arrow files (expected {EXPECTED_WIKI_DPR_ARROW_FILES})")

    print(f"⏳ Concatenating {len(arrow_files)} Arrow files...")
    start_time = time.time()

    datasets_list = [datasets.Dataset.from_file(str(f)) for f in arrow_files]
    indexed_dataset = datasets.concatenate_datasets(datasets_list)

    print(f"💾 Saving concatenated dataset to {concatenated_path}...")
    indexed_dataset.save_to_disk(str(concatenated_path))
    wiki_dpr_volume.commit()

    elapsed = time.time() - start_time
    print(f"✓ Created in {elapsed/60:.1f} minutes")

    return {
        "status": "created",
        "num_passages": len(indexed_dataset),
        "time_seconds": elapsed
    }


def load_wiki_dpr_dataset_cached(num_files=None):
    """
    Load Wikipedia dataset with pre-built compressed FAISS index from cache.
    Includes validation to ensure correct dataset size.
    
    IMPORTANT: Uses 'compressed' config with pre-built index (matches RAG paper).
    
    Args:
        num_files: Optional number of Arrow files to load (default: None = all 161 files).
                   Use 10 for quick testing (~1.3M passages vs 21M).
                   Note: Subset mode builds index on-the-fly (pre-built index is for full dataset).

    Returns:
        datasets.Dataset: Wikipedia passages with embeddings + FAISS index
                         (21M passages full, ~1.3M if num_files=10)

    Raises:
        FileNotFoundError: If cached Arrow files are missing.
    """
    import datasets
    from pathlib import Path
    import time

    cache_dir = Path("/data")
    concatenated_path = cache_dir / "wiki_dpr_concatenated"
    # Fast path: load from concatenated cache (only if loading full dataset)
    if concatenated_path.exists() and num_files is None:
        print(f"⚡ Loading cached dataset from {concatenated_path}...")
        start = time.time()
        ds = datasets.load_from_disk(str(concatenated_path))
        load_time = time.time() - start

        # Validate dataset size
        delta = abs(len(ds) - EXPECTED_NUM_PASSAGES)
        if delta == 0:
            print(f"✓ Loaded {len(ds):,} passages in {load_time:.1f}s (validated)")
            return ds
        if delta <= PASSAGE_COUNT_TOLERANCE:
            print(
                "⚠️  Cache size off by "
                f"{delta:,} passages (expected {EXPECTED_NUM_PASSAGES:,}, got {len(ds):,}); using cache anyway."
            )
            return ds
        print(f"⚠️  Cache validation failed: expected {EXPECTED_NUM_PASSAGES:,} passages, got {len(ds):,}")
        print("⚠️  Falling back to Arrow files...")

    # Fallback: load from Arrow files (slow)
    if num_files is None:
        print("⚠️  Cache miss. Loading from Arrow files (12-18 min)...")
    else:
        print(f"⚡ SUBSET MODE: Loading {num_files} of 161 Arrow files...")

    arrow_files = find_wiki_dpr_arrow_files(cache_dir)

    if not arrow_files:
        raise FileNotFoundError(
            "No Arrow files found in cache. Run setup_wiki_dpr_dataset() first."
        )
    else:
        # Subset support: use only first N files
        if num_files is not None:
            arrow_files = arrow_files[:num_files]
            print(f"Found {len(arrow_files)} Arrow files (subset mode), concatenating...")
        else:
            print(f"Found {len(arrow_files)} Arrow files, concatenating...")

        start = time.time()
        datasets_list = [datasets.Dataset.from_file(str(f)) for f in arrow_files]
        indexed_dataset = datasets.concatenate_datasets(datasets_list)
        print(f"✓ Concatenated in {time.time() - start:.1f}s")

    # Validate final dataset
    if num_files is None:
        delta = abs(len(indexed_dataset) - EXPECTED_NUM_PASSAGES)
        if delta > PASSAGE_COUNT_TOLERANCE:
            print(
                f"⚠️  Warning: Dataset has {len(indexed_dataset):,} passages "
                f"(expected {EXPECTED_NUM_PASSAGES:,})"
            )
    elif num_files is not None:
        print(f"✓ Subset loaded: {len(indexed_dataset):,} passages from {num_files} files")

    return indexed_dataset


@app.function(
    image=image,
    volumes={
        "/data": wiki_dpr_volume,
        "/indexes": faiss_index_volume,
    },
    cpu=8,
    memory=65536,  # 64GB RAM
    timeout=7200,  # 2 hours
)
def build_faiss_index(force_rebuild: bool = False):
    """
    Build FAISS HNSW index from 21M Wikipedia passage embeddings.
    Idempotent: skips if index already exists unless force_rebuild=True.

    Args:
        force_rebuild: If True, rebuild even if index exists

    Returns:
        Dict with status and metadata
    """
    import faiss
    import numpy as np
    import datasets
    import time
    import json
    from pathlib import Path

    index_path = "/indexes/wiki_dpr_hnsw.index"
    metadata_path = "/indexes/wiki_dpr_hnsw.metadata.json"

    # Idempotency check
    if Path(index_path).exists() and not force_rebuild:
        print(f"✓ FAISS index already exists at {index_path}")

        try:
            # Validate index
            index = faiss.read_index(index_path)
            print(f"✓ Index validated: {index.ntotal:,} vectors")

            # Show metadata if available
            if Path(metadata_path).exists():
                with open(metadata_path) as f:
                    metadata = json.load(f)
                print(f"  Built: {metadata.get('build_date', 'unknown')}")
                print(f"  Build time: {metadata.get('build_time_seconds', 0)/60:.1f} min")

            return {
                "status": "cached",
                "num_vectors": index.ntotal,
                "path": index_path
            }
        except Exception as e:
            print(f"⚠️  Index corrupt ({e}), rebuilding...")

    # Load dataset
    print("Loading Wikipedia dataset...")
    start_load = time.time()
    indexed_dataset = load_wiki_dpr_dataset_cached()
    load_time = time.time() - start_load
    print(f"✓ Loaded {len(indexed_dataset):,} passages in {load_time:.1f}s")

    # Extract embeddings
    print("Extracting embeddings...")
    start_extract = time.time()

    embeddings = np.vstack([
        np.array(batch_embeddings, dtype=np.float32)
        for batch_embeddings in indexed_dataset["embeddings"]
    ])

    extract_time = time.time() - start_extract
    print(f"✓ Extracted {embeddings.shape[0]:,} vectors ({embeddings.shape[1]}D) in {extract_time:.1f}s")

    # Build HNSW index
    print("Building FAISS HNSW index...")
    start_build = time.time()

    dimension = embeddings.shape[1]  # 768
    index = faiss.IndexHNSWFlat(dimension, 128)  # M=128 links per node
    index.hnsw.efConstruction = 40

    print(f"  Adding {embeddings.shape[0]:,} vectors...")
    index.add(embeddings)

    build_time = time.time() - start_build
    print(f"✓ Built index in {build_time/60:.1f} minutes")

    # Save index
    print(f"Saving to {index_path}...")
    start_save = time.time()
    faiss.write_index(index, index_path)
    save_time = time.time() - start_save
    print(f"✓ Saved in {save_time:.1f}s")

    # Save metadata
    total_time = time.time() - start_load
    metadata = {
        "build_date": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "num_vectors": int(embeddings.shape[0]),
        "dimension": int(dimension),
        "index_type": "HNSW",
        "hnsw_m": 128,
        "build_time_seconds": round(total_time, 2),
        "load_time_seconds": round(load_time, 2),
        "extract_time_seconds": round(extract_time, 2),
        "faiss_build_time_seconds": round(build_time, 2),
        "save_time_seconds": round(save_time, 2),
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    faiss_index_volume.commit()

    print(f"\n✓ FAISS index built successfully in {total_time/60:.1f} minutes")
    return {
        "status": "built",
        "num_vectors": metadata["num_vectors"],
        "build_time_seconds": total_time
    }


# ============================================================================
# Evaluation Functions
# ============================================================================

def load_questions_and_answers(dataset_name: str, gold_data_mode: str = "qa"):
    """Load evaluation questions and gold answers from volume."""
    import pandas as pd
    import ast

    base_dir = Path("/dpr_data")
    questions_file = base_dir / f"{dataset_name}.questions"

    if gold_data_mode == "qa":
        answers_file = base_dir / f"{dataset_name}.answers_qa"
    else:
        answers_file = base_dir / f"{dataset_name}.pages"

    # Load questions
    with open(questions_file, "r") as f:
        questions = [line.strip() for line in f.readlines()]

    # Load answers
    if gold_data_mode == "qa":
        data = pd.read_csv(answers_file, sep="\t", header=None)
        answers = [ast.literal_eval(answer_list) for answer_list in data[1]]
    else:
        with open(answers_file, "r") as f:
            references = [line.strip() for line in f.readlines()]
        answers = [[ref] for ref in references]

    return questions, answers


def ensure_faiss_index_exists(auto_build: bool = True):
    """
    Ensure FAISS index exists, building automatically if missing.

    Args:
        auto_build: If True, automatically build missing index (60-90 min)

    Returns:
        str: Path to FAISS index

    Raises:
        FileNotFoundError: If index missing and auto_build=False
    """
    from pathlib import Path

    index_path = "/indexes/wiki_dpr_hnsw.index"

    if Path(index_path).exists():
        return index_path

    if not auto_build:
        raise FileNotFoundError(
            f"FAISS index not found at {index_path}. "
            "Run build_faiss_index() or enable auto_build=True."
        )

    print("⚠️  FAISS index missing. Building automatically...")
    print("⏳ This will take 60-90 minutes and cost ~$3-5.")

    build_result = build_faiss_index.remote(force_rebuild=False)

    if build_result["status"] not in ("built", "cached"):
        raise RuntimeError(f"FAISS build failed: {build_result}")

    print(f"✓ FAISS index ready with {build_result['num_vectors']:,} vectors")
    return index_path


def save_evaluation_results(
    dataset_name: str,
    model_name: str,
    eval_type: str,
    predictions: list,
    metrics: dict = None
):
    """
    Save evaluation results with structured naming and metadata.

    Format: /results/{timestamp}_{model}_{dataset}_{eval_type}/
        - predictions.txt
        - metrics.json
        - summary.txt

    Args:
        dataset_name: e.g., "biencoder-nq-dev"
        model_name: e.g., "facebook/rag-sequence-nq"
        eval_type: "retrieval" or "e2e"
        predictions: List of predictions (strings)
        metrics: Optional dict of metrics

    Returns:
        str: Path to results directory
    """
    from pathlib import Path
    import json
    import time

    # Extract short model name
    model_short = model_name.split("/")[-1]

    # Timestamp for uniqueness
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    # Structured directory name
    run_dir = Path("/results") / f"{timestamp}_{model_short}_{dataset_name}_{eval_type}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save predictions
    predictions_file = run_dir / "predictions.txt"
    predictions_file.write_text("\n".join(str(p) for p in predictions))
    print(f"✓ Saved predictions to {predictions_file}")

    # Save metrics with metadata
    if metrics is not None:
        metrics_file = run_dir / "metrics.json"
        metadata = {
            "model": model_name,
            "dataset": dataset_name,
            "eval_type": eval_type,
            "timestamp": timestamp,
            "num_predictions": len(predictions),
            "metrics": metrics
        }
        with open(metrics_file, "w") as f:
            json.dump(metadata, f, indent=2)
        print(f"✓ Saved metrics to {metrics_file}")

        # Also save human-readable summary
        summary_file = run_dir / "summary.txt"
        with open(summary_file, "w") as f:
            f.write(f"Model: {model_name}\n")
            f.write(f"Dataset: {dataset_name}\n")
            f.write(f"Eval Type: {eval_type}\n")
            f.write(f"Timestamp: {timestamp}\n")
            f.write(f"Predictions: {len(predictions)}\n")
            f.write(f"\nMetrics:\n")
            for key, value in metrics.items():
                f.write(f"  {key}: {value}\n")

    return str(run_dir)


@app.function(
    image=image,
    volumes={"/results": results_volume},
    cpu=2,
    memory=2048,
)
def cleanup_old_results(keep_latest: int = 10):
    """
    Clean up old evaluation results, keeping only the latest N runs per model+dataset.

    Args:
        keep_latest: Number of latest runs to keep per model+dataset combination

    Returns:
        Dict with cleanup statistics
    """
    from pathlib import Path
    from collections import defaultdict
    import shutil

    runs_by_key = defaultdict(list)

    # Group runs by model+dataset+eval_type
    for run_dir in Path("/results").iterdir():
        if not run_dir.is_dir():
            continue

        # Parse: {timestamp}_{model}_{dataset}_{eval_type}
        parts = run_dir.name.split("_")
        if len(parts) < 4:
            continue  # Skip malformed directories

        timestamp = parts[0]
        key = "_".join(parts[1:])  # model_dataset_eval_type

        runs_by_key[key].append((timestamp, run_dir))

    # Delete old runs
    deleted_count = 0
    deleted_size = 0

    for key, runs in runs_by_key.items():
        # Sort by timestamp (newest first)
        runs.sort(reverse=True)

        # Delete runs beyond keep_latest
        for timestamp, run_dir in runs[keep_latest:]:
            # Calculate size
            dir_size = sum(
                f.stat().st_size for f in run_dir.rglob("*") if f.is_file()
            )

            # Delete
            shutil.rmtree(run_dir)
            deleted_count += 1
            deleted_size += dir_size
            print(f"🗑️  Deleted: {run_dir.name} ({dir_size / 1024 / 1024:.1f} MB)")

    results_volume.commit()

    summary = {
        "deleted_runs": deleted_count,
        "deleted_mb": round(deleted_size / 1024 / 1024, 2),
        "kept_per_key": keep_latest,
        "total_keys": len(runs_by_key)
    }

    print(f"\n✓ Cleanup complete:")
    print(f"  Deleted: {deleted_count} runs ({summary['deleted_mb']} MB)")
    print(f"  Keeping: {keep_latest} latest runs per model+dataset")

    return summary


def evaluate_batch_retrieval_impl(rag_model, questions: List[str], device, n_docs: int = 5, debug_log: bool = False):
    """
    Evaluate retrieval performance for a batch of questions.
    Based on eval_rag.py:83-113.

    Args:
        rag_model: The RAG model
        questions: List of questions
        device: torch device
        n_docs: Number of documents to retrieve
        debug_log: If True, log retrieval details for first question in batch
    """
    import torch

    def strip_title(title):
        if title.startswith('"'):
            title = title[1:]
        if title.endswith('"'):
            title = title[:-1]
        return title

    retriever_input_ids = rag_model.retriever.question_encoder_tokenizer.batch_encode_plus(
        questions,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )["input_ids"].to(device)

    question_enc_outputs = rag_model.rag.question_encoder(retriever_input_ids)
    question_enc_pool_output = question_enc_outputs[0]

    result = rag_model.retriever(
        retriever_input_ids,
        question_enc_pool_output.cpu().detach().to(torch.float32).numpy(),
        prefix=rag_model.rag.generator.config.prefix,
        n_docs=n_docs,
        return_tensors="pt",
    )

    all_docs = rag_model.retriever.index.get_doc_dicts(result.doc_ids)

    # Debug logging for first question
    if debug_log and len(questions) > 0:
        print(f"\n{'='*80}")
        print(f"RETRIEVAL DEBUG (first question in batch)")
        print(f"{'='*80}")
        print(f"Question: {questions[0]}")
        print(f"Retrieved {n_docs} documents:")
        first_docs = all_docs[0]
        for i, (title, text) in enumerate(zip(first_docs["title"], first_docs["text"])):
            title_clean = strip_title(title)
            text_preview = text[:100].replace('\n', ' ') + "..." if len(text) > 100 else text
            print(f"  [{i+1}] {title_clean}")
            print(f"      {text_preview}")
        if hasattr(result, 'doc_scores') and result.doc_scores is not None:
            print(f"Retrieval scores: {result.doc_scores[0].tolist()}")
        print(f"{'='*80}\n")

    provenance_strings = []
    for docs in all_docs:
        provenance = [strip_title(title) for title in docs["title"]]
        provenance_strings.append("\t".join(provenance))

    return provenance_strings


def evaluate_batch_e2e_impl(
    rag_model,
    questions: List[str],
    device,
    num_beams: int = 4,
    min_length: int = 5,  # Changed from 1 to 5 to prevent trivial answers
    max_length: int = 50,
    debug_log: bool = False,
    seed: int = 42,
):
    """
    Evaluate end-to-end performance (retrieval + generation) for a batch of questions.
    Based on eval_rag.py:116-140.

    Args:
        rag_model: The RAG model
        questions: List of questions
        device: torch device
        num_beams: Number of beams for generation
        min_length: Minimum generation length
        max_length: Maximum generation length
        debug_log: Enable debug logging
        seed: Random seed for reproducible generation
        debug_log: If True, log generation details for first question in batch
    """
    import torch

    # Set seed for reproducible generation
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    with torch.no_grad():
        inputs_dict = rag_model.retriever.question_encoder_tokenizer.batch_encode_plus(
            questions, return_tensors="pt", padding=True, truncation=True
        )

        input_ids = inputs_dict.input_ids.to(device)
        attention_mask = inputs_dict.attention_mask.to(device)

        outputs = rag_model.generate(
            input_ids,
            attention_mask=attention_mask,
            num_beams=num_beams,
            min_length=min_length,
            max_length=max_length,
            early_stopping=False,
            num_return_sequences=1,
            # NOTE: bad_words_ids=[[0, 0]] was removed - it caused 1-token generation bug
        )

        answers = rag_model.retriever.generator_tokenizer.batch_decode(
            outputs, skip_special_tokens=True
        )

        # Debug logging for first question
        if debug_log and len(questions) > 0:
            print(f"\n{'='*80}")
            print(f"E2E GENERATION DEBUG (first question in batch)")
            print(f"{'='*80}")
            print(f"Question: {questions[0]}")
            print(f"Generated Answer: {answers[0]}")
            print(f"Generation params: num_beams={num_beams}, min_len={min_length}, max_len={max_length}")
            print(f"{'='*80}\n")

    return answers


@app.function(
    image=image,
    volumes={
        "/data": wiki_dpr_volume,
        "/models": hf_model_volume,
        "/results": results_volume,
        "/dpr_data": dpr_data_volume,
    },
    cpu=8,
    memory=16384,  # 16GB RAM
    timeout=5400,  # 90 minutes
)
def evaluate_retrieval(
    model_name: str = "facebook/rag-sequence-nq",
    dataset_name: str = "biencoder-nq-dev",
    k: int = 1,
    n_docs: int = 5,
    batch_size: int = 8,
    max_questions: int = None,
    num_files: int = None,
):
    """
    Run retrieval evaluation (Precision@k).
    Resources: 16GB RAM, 8 CPU cores
    Runtime: ~15-20 minutes for 6,515 questions (full dataset)
             ~2-3 minutes for subset (num_files=10)
    Cost: ~$0.50 per run (full), ~$0.10 (subset)

    Args:
        num_files: Number of Arrow files to load (default: None = all 161 files).
                   Use 10 for quick testing (~1.3M passages vs 21M).
    """
    import torch
    from transformers import RagSequenceForGeneration, RagRetriever
    import faiss
    import datasets
    from tqdm import tqdm

    print("=" * 80)
    print("RETRIEVAL EVALUATION")
    print("=" * 80)
    print(f"Model: {model_name}")
    print(f"Dataset: {dataset_name}")
    print(f"Precision@{k}")
    print(f"Batch size: {batch_size}")
    if num_files:
        print(f"SUBSET MODE: Using {num_files} of 161 Arrow files (~{num_files * 130000:,} passages)")
    print()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print()

    # Load wiki_dpr dataset using cached version (with optional subset)
    print("Loading wiki_dpr dataset...")
    indexed_dataset = load_wiki_dpr_dataset_cached(num_files=num_files)
    print(f"✓ Loaded dataset with {len(indexed_dataset):,} passages")

    # For subset mode, build FAISS index on-the-fly (faster than downloading full index)
    # For full dataset, load the pre-built compressed index from cache
    if num_files is not None:
        print("Building FAISS index for subset (this will take ~1-2 min)...")
        start_time = time.time()
        indexed_dataset.add_faiss_index("embeddings", metric_type=faiss.METRIC_INNER_PRODUCT)
        elapsed = time.time() - start_time
        print(f"✓ FAISS index built in {elapsed:.1f}s")
    else:
        attach_prebuilt_faiss_index(indexed_dataset, Path("/data"))

    indexed_dataset.set_format("numpy", columns=["embeddings"], output_all_columns=True)
    print()

    # Load RAG model with custom FAISS index
    print(f"Loading RAG model: {model_name}...")
    retriever = RagRetriever.from_pretrained(
        model_name,
        indexed_dataset=indexed_dataset,
        index_name="custom",
    )

    model = RagSequenceForGeneration.from_pretrained(
        model_name,
        retriever=retriever,
    )
    model.to(device)
    print("Model loaded successfully")
    print()

    # Load evaluation data
    print("Loading evaluation questions and gold answers...")
    questions, gold_answers = load_questions_and_answers(dataset_name, gold_data_mode="ans")

    if max_questions:
        questions = questions[:max_questions]
        gold_answers = gold_answers[:max_questions]

    print(f"Total questions: {len(questions):,}")
    print()

    # Run evaluation with debug logging for first batch
    print("Running retrieval evaluation...")
    print("(Debug logging enabled for first batch to diagnose performance issues)")
    predictions = []

    for batch_idx, i in enumerate(tqdm(range(0, len(questions), batch_size))):
        batch_questions = questions[i:i + batch_size]
        # Enable debug logging for first batch only
        debug_log = (batch_idx == 0)
        batch_predictions = evaluate_batch_retrieval_impl(
            model, batch_questions, device, n_docs=n_docs, debug_log=debug_log
        )
        predictions.extend(batch_predictions)

    # Calculate Precision@k
    print()
    print("Calculating Precision@k...")
    em = total = 0
    for hypo, reference in zip(predictions, gold_answers):
        hypo_provenance = set(hypo.split("\t")[:k])
        ref_provenance = set(reference[0].split("\t"))
        total += 1
        em += len(hypo_provenance & ref_provenance) / k

    precision = 100.0 * em / total

    # Save results with structured naming
    metrics_dict = {
        f"precision_at_{k}": precision
    }

    run_dir = save_evaluation_results(
        dataset_name=dataset_name,
        model_name=model_name,
        eval_type="retrieval",
        predictions=predictions,
        metrics=metrics_dict
    )

    print()
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Precision@{k}: {precision:.2f}%")
    print(f"Results saved to: {run_dir}")
    print("=" * 80)

    # Commit results volume
    results_volume.commit()

    return {
        "precision_at_k": precision,
        "k": k,
        "num_questions": len(questions),
        "results_dir": run_dir,
    }


@app.function(
    image=image,
    volumes={
        "/data": wiki_dpr_volume,
        "/models": hf_model_volume,
        "/results": results_volume,
        "/dpr_data": dpr_data_volume,
    },
    gpu="L40S",  # 48GB VRAM, $1.60/hr
    cpu=8,
    memory=65536,  # 64GB RAM (increased from 32GB due to OOM with full dataset)
    timeout=7200,  # 2 hours for full evaluation
)
def evaluate_e2e(
    model_name: str = "facebook/rag-sequence-nq",
    dataset_name: str = "biencoder-nq-dev",
    batch_size: int = 16,  # Increased from 8 for better throughput
    num_beams: int = 4,
    min_length: int = 5,  # Changed from 1 to 5 to prevent trivial answers
    max_length: int = 50,
    max_questions: int = None,
    use_fp16: bool = True,  # Enable half-precision inference
    seed: int = 42,  # Random seed for reproducible generation
    num_files: int = None,
    n_docs: int = 5,  # Number of documents to retrieve (for k-value ablation)
):
    """
    Run end-to-end evaluation (retrieval + generation, EM and F1 metrics).
    Resources: L40S GPU (48GB VRAM), 64GB RAM
    Runtime: ~25-35 minutes for 6,515 questions (full dataset)
             ~3-5 minutes for subset (num_files=10)
    Cost: ~$1.50 per run (full), ~$0.20 (subset)

    Args:
        num_files: Number of Arrow files to load (default: None = all 161 files).
                   Use 10 for quick testing (~1.3M passages vs 21M).

    Note: Higher batch size improves throughput but increases memory usage.
    With FP16 inference:
      - batch_size=8  → ~32GB RAM
      - batch_size=16 → ~48GB RAM
      - batch_size=32 → ~64GB RAM
    """
    import torch
    from transformers import RagSequenceForGeneration, RagRetriever
    import faiss
    import datasets
    from tqdm import tqdm

    print("=" * 80)
    print("END-TO-END EVALUATION")
    print("=" * 80)
    print(f"Model: {model_name}")
    print(f"Dataset: {dataset_name}")
    print(f"Metrics: Exact Match (EM), F1 Score")
    print(f"Batch size: {batch_size}")
    print(f"Generation params: num_beams={num_beams}, min_length={min_length}, max_length={max_length}")
    if num_files:
        print(f"SUBSET MODE: Using {num_files} of 161 Arrow files (~{num_files * 130000:,} passages)")
    print()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    if use_fp16:
        print("Using FP16 inference for faster generation")
    print()

    # Load wiki_dpr dataset using cached version (with optional subset)
    print("Loading wiki_dpr dataset...")
    indexed_dataset = load_wiki_dpr_dataset_cached(num_files=num_files)
    print(f"✓ Loaded dataset with {len(indexed_dataset):,} passages")

    # For subset mode, build FAISS index on-the-fly (faster than downloading full index)
    # For full dataset, load the pre-built compressed index from cache
    if num_files is not None:
        print("Building FAISS index for subset (this will take ~1-2 min)...")
        start_time = time.time()
        indexed_dataset.add_faiss_index("embeddings", metric_type=faiss.METRIC_INNER_PRODUCT)
        elapsed = time.time() - start_time
        print(f"✓ FAISS index built in {elapsed:.1f}s")
    else:
        attach_prebuilt_faiss_index(indexed_dataset, Path("/data"))

    indexed_dataset.set_format("numpy", columns=["embeddings"], output_all_columns=True)
    print()

    # Detect model type and load appropriate model class
    model_type = infer_model_type(model_name)
    print(f"Detected model type: {model_type}")

    # Adjust batch size for RAG-Token (higher memory requirements)
    original_batch_size = batch_size
    if model_type == "rag_token" and batch_size > 4:
        batch_size = 4
        print(f"⚠️  Reducing batch size for RAG-Token: {original_batch_size} → {batch_size}")

    # Load RAG model with custom FAISS index and optional FP16
    print(f"Loading RAG model: {model_name}...")
    retriever = RagRetriever.from_pretrained(
        model_name,
        indexed_dataset=indexed_dataset,
        index_name="custom",
        n_docs=n_docs,  # Number of documents to retrieve (for k-value ablation)
    )

    model_kwargs = {"retriever": retriever}
    if use_fp16:
        model_kwargs["torch_dtype"] = torch.float16

    # Dynamically load correct model class
    from transformers import RagTokenForGeneration, RagSequenceForGeneration

    if model_type == "rag_token":
        print("Loading RagTokenForGeneration...")
        model = RagTokenForGeneration.from_pretrained(
            model_name,
            **model_kwargs
        )
    else:  # rag_sequence or bart (bart uses sequence)
        print("Loading RagSequenceForGeneration...")
        model = RagSequenceForGeneration.from_pretrained(
            model_name,
            **model_kwargs
        )

    if use_fp16:
        model = model.half()  # Ensure all parameters are FP16

    model.eval()
    model.to(device)
    print(f"✓ Model loaded successfully (type: {model_type}, batch_size: {batch_size})")
    print()

    # Load evaluation data
    print("Loading evaluation questions and gold answers...")
    questions, gold_answers = load_questions_and_answers(dataset_name, gold_data_mode="qa")

    if max_questions:
        questions = questions[:max_questions]
        gold_answers = gold_answers[:max_questions]

    print(f"Total questions: {len(questions):,}")
    print()

    # Run evaluation with memory management and debug logging
    print("Running end-to-end evaluation...")
    print("(Debug logging enabled for first batch to diagnose performance issues)")
    start_time = time.time()
    predictions = []
    batch_count = 0

    for batch_idx, i in enumerate(tqdm(range(0, len(questions), batch_size))):
        batch_questions = questions[i:i + batch_size]
        # Enable debug logging for first batch only
        debug_log = (batch_idx == 0)
        batch_predictions = evaluate_batch_e2e_impl(
            model,
            batch_questions,
            device,
            num_beams=num_beams,
            min_length=min_length,
            max_length=max_length,
            debug_log=debug_log,
            seed=seed,
        )
        predictions.extend(batch_predictions)
        batch_count += 1

        # Periodic memory cleanup (every 10 batches)
        if batch_count % 10 == 0:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

    # Final cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    eval_time = time.time() - start_time

    # Calculate metrics
    print()
    print("Calculating EM and F1 metrics...")
    f1_total = em_total = 0
    for prediction, ground_truths in zip(predictions, gold_answers):
        em_total += metric_max_over_ground_truths(exact_match_score, prediction, ground_truths)
        f1_total += metric_max_over_ground_truths(f1_score, prediction, ground_truths)

    em = 100.0 * em_total / len(predictions)
    f1 = 100.0 * f1_total / len(predictions)

    # Save results with structured naming
    metrics_dict = {
        "exact_match": em,
        "f1": f1,
        "num_questions": len(predictions),
        "batch_size": batch_size,
        "eval_time_seconds": eval_time,
    }

    run_dir = save_evaluation_results(
        dataset_name=dataset_name,
        model_name=model_name,
        eval_type="e2e",
        predictions=predictions,
        metrics=metrics_dict
    )

    print()
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Exact Match: {em:.2f}%")
    print(f"F1 Score: {f1:.2f}%")
    print(f"Evaluation time: {eval_time:.1f} seconds ({eval_time/60:.1f} minutes)")
    print(f"Results saved to: {run_dir}")
    print("=" * 80)

    # Commit results volume
    results_volume.commit()

    return {
        "exact_match": em,
        "f1_score": f1,
        "num_questions": len(questions),
        "eval_time_seconds": eval_time,
        "results_dir": run_dir,
    }


# ============================================================================
# Entry Points
# ============================================================================

@app.local_entrypoint()
def setup_all():
    """Complete setup: DPR data, Wiki dataset, and concatenated cache."""
    from pathlib import Path
    import time

    print("=" * 80)
    print("PHASE 0: Complete Modal RAG Setup")
    print("=" * 80)
    print()

    # Step 1: Upload DPR evaluation data (handles existing files)
    print("Step 1/3: Uploading DPR evaluation data...")
    setup_dpr_data(verify=True)
    print()

    # Step 2: Download wiki_dpr dataset
    print("Step 2/3: Downloading Wikipedia dataset (70GB, ~2-3 hours)...")
    dataset_result = setup_wiki_dpr_dataset.remote()
    print(f"✓ Dataset setup complete: {dataset_result}")
    print()

    # Step 3: Prepare concatenated cache (NEW - saves 60-96 min per Phase A)
    print("Step 3/3: Preparing concatenated dataset cache (~15-20 min)...")
    cache_result = prepare_concatenated_dataset.remote()
    if cache_result["status"] == "created":
        print(f"✓ Created cache with {cache_result['num_passages']:,} passages")
    else:
        print(f"✓ Cache already exists with {cache_result['num_passages']:,} passages")
    print()

    print("=" * 80)
    print("SETUP COMPLETE!")
    print("=" * 80)
    print("You can now run evaluations using:")
    print("  modal run extensions/modal/modal_rag_eval.py::run_retrieval --model MODEL --dataset DATASET")
    print("  modal run extensions/modal/modal_rag_eval.py::run_e2e --model MODEL --dataset DATASET")
    print("=" * 80)


@app.local_entrypoint()
def setup_dataset():
    """Step 2 only: Download wiki_dpr dataset."""
    print("Downloading wiki_dpr dataset...")
    print("This will take 2-3 hours (~70GB, 161 Arrow files, compressed config)...")
    dataset_result = setup_wiki_dpr_dataset.remote()
    print(f"Dataset setup complete: {dataset_result}")


@app.local_entrypoint()
def setup_index():
    """Deprecated: prebuilt compressed index is used; no manual build required."""
    print("FAISS index build is deprecated. Prebuilt compressed index is used.")
    print("No action needed.")
    return {"status": "deprecated"}


@app.local_entrypoint()
def run_retrieval(
    model: str = "facebook/rag-sequence-nq",
    dataset: str = "biencoder-nq-dev",
    k: int = 1,
    n_docs: int = 5,
    batch_size: int = 8,
    max_questions: int = None,
    num_files: int = None,
):
    """Run retrieval evaluation.

    Args:
        num_files: Number of Arrow files to load (default: None = all 161 files).
                   Use 10 for quick testing (~1.3M passages vs 21M).
                   Example: --num-files 10
    """
    result = evaluate_retrieval.remote(
        model_name=model,
        dataset_name=dataset,
        k=k,
        n_docs=n_docs,
        batch_size=batch_size,
        max_questions=max_questions,
        num_files=num_files,
    )
    print()
    print("Evaluation complete!")
    print(f"Results: {result}")
    return result


@app.local_entrypoint()
def run_e2e(
    model: str = "facebook/rag-sequence-nq",
    dataset: str = "biencoder-nq-dev",
    batch_size: int = 16,
    num_beams: int = 4,
    max_questions: int = None,
    use_fp16: bool = True,
    seed: int = 42,
    num_files: int = None,
    n_docs: int = 5,  # Number of documents to retrieve (for k-value ablation)
):
    """Run end-to-end evaluation (recommended).

    Args:
        num_files: Number of Arrow files to load (default: None = all 161 files).
                   Use 10 for quick testing (~1.3M passages vs 21M).
                   Example: --num-files 10
        n_docs: Number of documents to retrieve (default: 5).
                For k-value ablation study. Example: --n-docs 10
    """
    result = evaluate_e2e.remote(
        model_name=model,
        dataset_name=dataset,
        batch_size=batch_size,
        num_beams=num_beams,
        max_questions=max_questions,
        use_fp16=use_fp16,
        seed=seed,
        num_files=num_files,
        n_docs=n_docs,
    )
    print()
    print("Evaluation complete!")
    print(f"Results: {result}")
    return result


@app.local_entrypoint()
def cleanup_results(keep_latest: int = 10):
    """Clean up old evaluation results, keeping only latest N per model+dataset."""
    print(f"Cleaning up old results (keeping latest {keep_latest} per model+dataset)...")
    result = cleanup_old_results.remote(keep_latest=keep_latest)
    print()
    print("Cleanup complete!")
    print(f"Summary: {result}")
    return result


if __name__ == "__main__":
    # If running as script, show usage
    print(__doc__)
