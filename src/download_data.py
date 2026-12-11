import argparse
import os
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from .data import ELLIPTIC_FILES, RAW_DIR

KAGGLE_SLUG = "ellipticco/elliptic-data-set"
AMAZON_URL = "https://github.com/YingtongDou/CARE-GNN/raw/master/data/Amazon.zip"

ELLIPTIC_MANUAL = """
Elliptic: manual download
  1. Open https://www.kaggle.com/datasets/ellipticco/elliptic-data-set (log in).
  2. Read the licence / terms on that page and write them in data/README.md.
  3. Download and unzip. Copy these 3 files into {dest}:
       {files}
"""

AMAZON_MANUAL = """
Amazon: manual download
  1. Get Amazon.zip from the CARE-GNN repository (data folder), the same graph that
     GADBench and DGL's FraudAmazonDataset are built from.
  2. Read the repository licence and write it in data/README.md.
  3. Unzip and copy Amazon.mat into {dest}
"""


def _elliptic_ready(dest: Path) -> bool:
    return all((dest / name).exists() for name in ELLIPTIC_FILES.values())


def _has_kaggle_credentials() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    return (Path.home() / ".kaggle" / "kaggle.json").exists()


def download_elliptic() -> bool:
    dest = RAW_DIR / "elliptic"
    if _elliptic_ready(dest):
        print(f"Elliptic already present in {dest}")
        return True

    if shutil.which("kaggle") and _has_kaggle_credentials():
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                ["kaggle", "datasets", "download", "-d", KAGGLE_SLUG, "-p", tmp, "--unzip"]
            )
            if result.returncode == 0:
                dest.mkdir(parents=True, exist_ok=True)
                for name in ELLIPTIC_FILES.values():
                    found = next(Path(tmp).rglob(name), None)
                    if found is not None:
                        shutil.copy2(found, dest / name)
        if _elliptic_ready(dest):
            print(f"Elliptic saved to {dest}")
            return True

    print(ELLIPTIC_MANUAL.format(dest=dest, files="\n       ".join(ELLIPTIC_FILES.values())))
    return False


def download_amazon() -> bool:
    dest = RAW_DIR / "amazon"
    target = dest / "Amazon.mat"
    if target.exists():
        print(f"Amazon already present in {dest}")
        return True

    try:
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "Amazon.zip"
            urllib.request.urlretrieve(AMAZON_URL, zip_path)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(tmp)
            found = next(Path(tmp).rglob("Amazon.mat"), None)
            if found is None:
                raise FileNotFoundError("Amazon.mat not found inside the zip")
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(found, target)
        print(f"Amazon saved to {target}")
        return True
    except Exception as exc:
        print(f"Automatic download failed: {exc}")
        print(AMAZON_MANUAL.format(dest=dest))
        return False


def check() -> None:
    for label, path in [
        *[(f"elliptic/{n}", RAW_DIR / "elliptic" / n) for n in ELLIPTIC_FILES.values()],
        ("amazon/Amazon.mat", RAW_DIR / "amazon" / "Amazon.mat"),
    ]:
        if path.exists():
            print(f"OK       {label}  ({path.stat().st_size / 1e6:.1f} MB)")
        else:
            print(f"MISSING  {label}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download or check the project datasets")
    parser.add_argument("what", choices=["elliptic", "amazon", "all", "check"])
    args = parser.parse_args()
    if args.what in ("elliptic", "all"):
        download_elliptic()
    if args.what in ("amazon", "all"):
        download_amazon()
    check()


if __name__ == "__main__":
    main()
