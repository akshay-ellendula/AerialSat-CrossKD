"""Reproducible download script for NWPU VHR-10 via the Kaggle API.

Dataset URL: https://www.kaggle.com/datasets/larbisck/nwpu-vhr-10
"""

import argparse
import os
import subprocess
import sys


DATASET_SLUG = "larbisck/nwpu-vhr-10"
DATASET_URL = f"https://www.kaggle.com/datasets/{DATASET_SLUG}"


def main():
    parser = argparse.ArgumentParser(description="Download NWPU VHR-10 from Kaggle.")
    parser.add_argument("--output-dir", default="data/raw/nwpu-vhr-10", help="Target directory for dataset files.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    cmd = [sys.executable, "-m", "kaggle", "datasets", "download", "-d", DATASET_SLUG, "-p", args.output_dir, "--unzip"]
    print(f"Dataset URL: {DATASET_URL}")
    print("Running:", " ".join(cmd))
    print("Ensure KAGGLE_API_TOKEN (or ~/.kaggle/kaggle.json) is configured before running.")
    subprocess.check_call(cmd)
    print(f"NWPU VHR-10 extracted to: {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
