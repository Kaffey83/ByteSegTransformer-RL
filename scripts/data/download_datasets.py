"""
download_datasets.py — 下载数据集和模型
================================================================
Downloads:
  1. WikiText-103-raw-v1 corpus  → dataset/wikitext103.txt
  2. Qwen3.5-2B model            → models/qwen/

Usage:
  python scripts/data/download_datasets.py
  python scripts/data/download_datasets.py --only wikitext
  python scripts/data/download_datasets.py --only qwen
"""
import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def download_wikitext103():
    """Download WikiText-103-raw-v1 from HuggingFace and save as plain text."""
    from datasets import load_dataset

    out_path = PROJECT_ROOT / "dataset" / "wikitext103.txt"
    if out_path.exists():
        size_mb = out_path.stat().st_size / 1024 / 1024
        print(f"  [skip] WikiText-103 already exists: {out_path} ({size_mb:.0f} MB)")
        return

    print("  Loading WikiText-103-raw-v1 from HuggingFace...")
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

    all_lines = []
    for split in ["train", "validation", "test"]:
        lines = [l.strip() for l in ds[split]["text"] if l.strip()]
        all_lines.extend(lines)
        print(f"    {split}: {len(lines):,} non-empty lines")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(all_lines))

    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f"  Saved {len(all_lines):,} lines to {out_path} ({size_mb:.0f} MB)")


def download_qwen_model():
    """Download Qwen3.5-2B model and tokenizer from HuggingFace mirror."""
    from huggingface_hub import snapshot_download

    model_dir = PROJECT_ROOT / "models" / "qwen"
    if model_dir.exists() and any(model_dir.glob("*.safetensors")):
        print(f"  [skip] Qwen3.5-2B already exists: {model_dir}")
        return

    # Use hf-mirror.com for Chinese users
    repo_id = "Qwen/Qwen3.5-2B"
    mirror_url = "https://hf-mirror.com"

    # Check if HF_ENDPOINT is already set
    hf_endpoint = os.environ.get("HF_ENDPOINT", mirror_url)
    print(f"  Downloading Qwen3.5-2B from {hf_endpoint} ...")
    print(f"  Repo: {repo_id}")
    print(f"  Target: {model_dir}")

    model_dir.mkdir(parents=True, exist_ok=True)

    # Set mirror for this download
    os.environ["HF_ENDPOINT"] = hf_endpoint

    snapshot_download(
        repo_id=repo_id,
        local_dir=str(model_dir),
        local_dir_use_symlinks=False,
    )

    # List downloaded files
    files = list(model_dir.iterdir())
    total_size = sum(f.stat().st_size for f in files if f.is_file())
    print(f"  Downloaded {len(files)} files ({total_size / 1024 / 1024 / 1024:.1f} GB)")


def main():
    ap = argparse.ArgumentParser(description="Download project datasets and models")
    ap.add_argument(
        "--only",
        type=str,
        choices=["wikitext", "qwen"],
        default=None,
        help="Download only one dataset (default: all)",
    )
    ap.add_argument(
        "--mirror",
        type=str,
        default="https://hf-mirror.com",
        help="HuggingFace mirror URL (default: https://hf-mirror.com)",
    )
    args = ap.parse_args()

    # Set mirror globally
    os.environ["HF_ENDPOINT"] = args.mirror
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    print("=" * 60)
    print("  Download Datasets & Models")
    print("=" * 60)

    if args.only is None or args.only == "wikitext":
        print("\n--- WikiText-103 Corpus ---")
        download_wikitext103()

    if args.only is None or args.only == "qwen":
        print("\n--- Qwen3.5-2B Model ---")
        download_qwen_model()

    print("\n" + "=" * 60)
    print("  All done!")
    print("=" * 60)


if __name__ == "__main__":
    main()