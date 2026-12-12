"""Download the MedMNIST image datasets used by the benchmark into data/.

    python download_data.py                       # breastmnist + pneumoniamnist (28x28)
    python download_data.py --names breastmnist

Uses the URLs and MD5 checksums published in the `medmnist` package when it is installed,
otherwise falls back to the Zenodo record directly. WDBC needs no download (it ships with scikit-learn).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import urllib.request

FALLBACK_RECORDS = ["https://zenodo.org/records/10519652/files/{name}.npz?download=1",
                    "https://zenodo.org/records/6496656/files/{name}.npz?download=1"]


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def candidates(name: str):
    try:
        from medmnist import INFO
        info = INFO[name]
        yield info["url"], info.get("MD5")
    except Exception:
        pass
    for url in FALLBACK_RECORDS:
        yield url.format(name=name), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=["breastmnist", "pneumoniamnist"])
    ap.add_argument("--data_dir", default="data")
    a = ap.parse_args()
    os.makedirs(a.data_dir, exist_ok=True)
    for name in a.names:
        dest = os.path.join(a.data_dir, f"{name}.npz")
        if os.path.exists(dest):
            print(f"{dest} already present"); continue
        for url, expected in candidates(name):
            try:
                print(f"downloading {name} from {url}")
                urllib.request.urlretrieve(url, dest)
            except Exception as e:
                print(f"  failed: {e}"); continue
            if expected and md5(dest) != expected:
                print("  MD5 mismatch, trying next source"); os.remove(dest); continue
            print(f"  saved {dest} ({os.path.getsize(dest) / 1e6:.1f} MB)")
            break
        else:
            raise SystemExit(f"could not download {name}; get {name}.npz from https://medmnist.com and put it in {a.data_dir}/")


if __name__ == "__main__":
    main()
