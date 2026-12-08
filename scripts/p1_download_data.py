"""Download the LogPulse datasets (Person 1, Phase 1).

Fetches the Loghub 2k samples and the full BGL and OpenStack archives into
data/raw/{bgl,openstack}/ and extracts them. data/ is gitignored, so every
teammate runs this once:

    python scripts/p1_download_data.py              # samples + full datasets
    python scripts/p1_download_data.py --samples    # 2k samples only (fast)

Sources: https://github.com/logpai/loghub (samples) and Zenodo record 8196385 (full).
"""
from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

LOGHUB_RAW = "https://raw.githubusercontent.com/logpai/loghub/master"
SAMPLES = {
    "bgl": ["BGL/BGL_2k.log", "BGL/BGL_2k.log_structured.csv", "BGL/BGL_2k.log_templates.csv"],
    "openstack": [
        "OpenStack/OpenStack_2k.log",
        "OpenStack/OpenStack_2k.log_structured.csv",
        "OpenStack/OpenStack_2k.log_templates.csv",
    ],
}
FULL = {
    "bgl": "https://zenodo.org/records/8196385/files/BGL.zip?download=1",
    "openstack": "https://zenodo.org/records/8196385/files/OpenStack.tar.gz?download=1",
}


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  exists  {dest.relative_to(ROOT)}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  get     {url}")
    with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r          {done / 2**20:7.1f} / {total / 2**20:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)
    return dest


def _safe_members(names: list[str], target: Path) -> None:
    root = target.resolve()
    for name in names:
        if not (target / name).resolve().is_relative_to(root):
            raise RuntimeError(f"unsafe path in archive: {name}")


def extract(archive: Path, target: Path) -> None:
    marker = target / f".extracted_{archive.name}"
    if marker.exists():
        print(f"  extracted already: {archive.name}")
        return
    print(f"  extract {archive.name}")
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            _safe_members(zf.namelist(), target)
            zf.extractall(target)
    else:
        with tarfile.open(archive) as tf:
            _safe_members(tf.getnames(), target)
            tf.extractall(target)
    marker.touch()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", action="store_true", help="only download the 2k samples")
    args = parser.parse_args()

    for dataset, files in SAMPLES.items():
        print(f"[{dataset}] samples")
        for f in files:
            download(f"{LOGHUB_RAW}/{f}", RAW / dataset / Path(f).name)

    if not args.samples:
        for dataset, url in FULL.items():
            print(f"[{dataset}] full dataset")
            name = url.split("/files/")[1].split("?")[0]
            archive = download(url, RAW / dataset / name)
            extract(archive, RAW / dataset)

    print("\nFiles in data/raw:")
    for p in sorted(RAW.rglob("*")):
        if p.is_file() and not p.name.startswith(".extracted_"):
            print(f"  {p.relative_to(RAW)}  ({p.stat().st_size / 2**20:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
