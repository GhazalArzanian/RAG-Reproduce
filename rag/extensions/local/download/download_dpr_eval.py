#!/usr/bin/env python3
import argparse
import gzip
import shutil
import sys
import urllib.request
from urllib.parse import urlparse
from pathlib import Path


BASE_URL = "https://dl.fbaipublicfiles.com/dpr/data/retriever"
KNOWN_FILES = {
    "biencoder-nq-train": "biencoder-nq-train.json.gz",
    "biencoder-nq-dev": "biencoder-nq-dev.json.gz",
    "biencoder-nq-test": "biencoder-nq-test.json.gz",
    "biencoder-trivia-train": "biencoder-trivia-train.json.gz",
    "biencoder-trivia-dev": "biencoder-trivia-dev.json.gz",
    "biencoder-webq-train": "biencoder-webq-train.json.gz",
    "biencoder-webq-dev": "biencoder-webq-dev.json.gz",
    "biencoder-curated-train": "biencoder-curated-train.json.gz",
    "biencoder-curated-dev": "biencoder-curated-dev.json.gz",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download DPR evaluation data.")
    parser.add_argument(
        "--name",
        choices=sorted(KNOWN_FILES.keys()),
        help="Known DPR dataset name (maps to the public DPR retriever bucket).",
    )
    parser.add_argument(
        "--url",
        help="Direct URL to a DPR .json.gz file (overrides --name).",
    )
    parser.add_argument(
        "--out_dir",
        default=str(Path(__file__).resolve().parents[1] / "data" / "dpr_data"),
        help="Output directory for the downloaded files.",
    )
    parser.add_argument(
        "--keep_gz",
        action="store_true",
        help="Keep the .gz file after extracting.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the target file exists.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List known dataset names and exit.",
    )
    return parser.parse_args()


def download(url: str, dest: Path, force: bool) -> None:
    if dest.exists() and not force:
        print(f"Exists, skipping: {dest}", file=sys.stderr)
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "rag-dpr-downloader/1.0"})
    with urllib.request.urlopen(req) as resp, open(dest, "wb") as f:
        total = resp.getheader("Content-Length")
        total_size = int(total) if total and total.isdigit() else None
        downloaded = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            if total_size:
                pct = (downloaded / total_size) * 100
                print(f"\rDownloading... {pct:5.1f}%", end="", file=sys.stderr)
        if total_size:
            print("", file=sys.stderr)


def extract_gz(src: Path, keep_gz: bool, force: bool) -> Path:
    if src.suffix != ".gz":
        return src
    dest = src.with_suffix("")
    if dest.exists() and not force:
        print(f"Exists, skipping: {dest}", file=sys.stderr)
        return dest
    with gzip.open(src, "rb") as fin, open(dest, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    if not keep_gz:
        src.unlink(missing_ok=True)
    return dest


def main() -> int:
    args = parse_args()
    if args.list:
        for name in sorted(KNOWN_FILES.keys()):
            print(name)
        return 0
    if not args.url and not args.name:
        print("Error: provide --name or --url.", file=sys.stderr)
        return 2

    if args.url:
        url = args.url
        filename = Path(urlparse(url).path).name
    else:
        filename = KNOWN_FILES[args.name]
        url = f"{BASE_URL}/{filename}"

    out_dir = Path(args.out_dir)
    dest_gz = out_dir / filename
    print(f"Downloading: {url}", file=sys.stderr)
    download(url, dest_gz, args.force)
    extracted = extract_gz(dest_gz, args.keep_gz, args.force)
    print(f"Saved: {extracted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
