"""Download helper for JobLens datasets.

Supports direct HTTPS download of Luke Barousse's Apache-2.0 Data Jobs dataset
from Hugging Face (no API key required) and prints manual instructions for the
optional Kaggle LinkedIn Job Postings (2023-2024) dataset.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"

LUKEBAROUSSE_URL = (
    "https://huggingface.co/datasets/lukebarousse/data_jobs/resolve/main/data_jobs.csv"
)
LUKEBAROUSSE_FILENAME = "data_jobs.csv"
CHUNK_SIZE = 1024 * 1024  # 1 MiB


def download_lukebarousse(
    dest_dir: Path = DEFAULT_RAW_DIR,
    force: bool = False,
    timeout: int = 60,
) -> Path:
    """Stream-download Luke Barousse's data_jobs.csv atomically."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / LUKEBAROUSSE_FILENAME

    if target.exists() and target.stat().st_size > 0 and not force:
        size_mb = target.stat().st_size / (1024 * 1024)
        print(f"Dataset already exists at {target} ({size_mb:.1f} MiB). Use --force to re-download.")
        return target

    part = dest_dir / f".{LUKEBAROUSSE_FILENAME}.part"
    request = urllib.request.Request(
        LUKEBAROUSSE_URL,
        headers={"User-Agent": "JobLens-Downloader/1.0 (https://huggingface.co)"},
    )

    print(f"Downloading lukebarousse/data_jobs from:\n  {LUKEBAROUSSE_URL}")
    print(f"Destination:\n  {target}")

    downloaded = 0
    last_reported_pct = -10
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, part.open("wb") as out:
            total_header = response.headers.get("Content-Length")
            total_bytes = int(total_header) if total_header and total_header.isdigit() else 0

            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)

                if total_bytes > 0:
                    pct = int((downloaded * 100) / total_bytes)
                    if pct >= last_reported_pct + 10 or pct == 100:
                        dl_mb = downloaded / (1024 * 1024)
                        tot_mb = total_bytes / (1024 * 1024)
                        print(f"  Progress: {pct:3d}% ({dl_mb:.1f} / {tot_mb:.1f} MiB)", flush=True)
                        last_reported_pct = pct
                elif downloaded % (20 * CHUNK_SIZE) == 0:
                    print(f"  Downloaded: {downloaded / (1024 * 1024):.1f} MiB", flush=True)

        if downloaded == 0:
            raise RuntimeError("Download completed with 0 bytes.")
        os.replace(part, target)
    except Exception:
        if part.exists():
            part.unlink(missing_ok=True)
        raise

    size_mb = target.stat().st_size / (1024 * 1024)
    print(f"Download complete: {target} ({size_mb:.1f} MiB)")
    return target


def print_linkedin_instructions(dest_dir: Path = DEFAULT_RAW_DIR) -> None:
    """Print manual steps for obtaining the optional Kaggle LinkedIn dataset."""
    print(
        "\nOptional LinkedIn Job Postings (2023-2024) dataset (CC BY 4.0):\n"
        "Kaggle requires account login or an API token, so download it manually:\n"
        "  1. Visit: https://www.kaggle.com/datasets/arshkon/linkedin-job-postings\n"
        f"  2. Extract postings.csv (and optionally companies.csv) into:\n     {dest_dir}\n"
        "  3. Rebuild the database with:\n"
        "     python -m src.clean_data --source linkedin\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download raw job postings dataset for JobLens.")
    parser.add_argument(
        "--dataset",
        choices=("lukebarousse", "linkedin-info"),
        default="lukebarousse",
        help="Dataset to download (default: lukebarousse from Hugging Face).",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Target directory (default: {DEFAULT_RAW_DIR}).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists.")
    parser.add_argument("--timeout", type=int, default=60, help="HTTP timeout in seconds.")
    args = parser.parse_args(argv)

    if args.dataset == "linkedin-info":
        print_linkedin_instructions(args.dest)
        return 0

    download_lukebarousse(dest_dir=args.dest, force=args.force, timeout=args.timeout)
    print_linkedin_instructions(args.dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
