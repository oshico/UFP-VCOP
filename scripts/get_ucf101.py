"""Download UCF101 (~6.9 GB) and extract only the 10 project classes into DEST/UCF-101.

    python scripts/get_ucf101.py            # DEST = data
    python scripts/get_ucf101.py /content/data

Works on Linux, macOS, Windows and Colab. The download resumes if interrupted. Extraction uses the
first tool found among unrar, 7z / 7zz, bsdtar (libarchive, reads RAR4) and, on Windows, the
built-in tar.exe (also libarchive). The class list is read from configs/base.yaml.
"""
import argparse
import http.client
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

URL = "https://www.crcv.ucf.edu/data/UCF101/UCF101.rar"
ROOT = Path(__file__).resolve().parent.parent


def _fetch(url, part):
    """One attempt: append to part from where it stopped. Returns the expected total size."""
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:  # server ignored the range: start again
            have = 0
        total = have + int(r.headers.get("Content-Length", 0))
        with open(part, "ab" if have else "wb") as f:
            done, shown = have, -1
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total and int(100 * done / total) != shown:
                    shown = int(100 * done / total)
                    print(f"\r  {done / 2**30:.2f} / {total / 2**30:.2f} GB ({shown} %)", end="", flush=True)
    print()
    return total


def download(url, dest, attempts=30):
    """Resumable download (the UCF server often drops long connections); dest appears only when complete."""
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, attempts + 1):
        try:
            total = _fetch(url, part)
            if not total or part.stat().st_size == total:
                part.rename(dest)
                return
            print(f"  connection closed at {part.stat().st_size} of {total} bytes; resuming")
        except (OSError, http.client.HTTPException) as e:  # URLError, timeouts, resets are OSError
            print(f"\n  attempt {attempt} failed ({e}); resuming in 5 s")
            time.sleep(5)
    raise SystemExit(f"Download still incomplete after {attempts} attempts; run again to resume.")


def extract_cmd(rar, dest, classes):
    members = [f"UCF-101/{c}/*" for c in classes]
    if not any(map(shutil.which, ("unrar", "7z", "7zz", "bsdtar"))) and shutil.which("apt-get") \
            and hasattr(os, "geteuid") and os.geteuid() == 0:  # Colab: root + apt, as before
        subprocess.run(["apt-get", "-qq", "install", "-y", "unrar"], check=False)
    if exe := shutil.which("unrar"):
        return [exe, "x", "-o+", "-idq", str(rar), *members, str(dest) + "/"]
    if exe := shutil.which("7z") or shutil.which("7zz"):
        return [exe, "x", "-y", "-bso0", "-bsp0", f"-o{dest}", str(rar), *members]
    if exe := shutil.which("bsdtar") or (platform.system() == "Windows" and shutil.which("tar")):
        return [exe, "-xf", str(rar), "-C", str(dest), *members]
    raise SystemExit(
        "No RAR extractor found. Install one of:\n"
        "  Arch: sudo pacman -S unrar   (or 7zip / libarchive for bsdtar)\n"
        "  Debian/Ubuntu/Colab: sudo apt-get install -y unrar\n"
        "  macOS: brew install libarchive   Windows 10+: tar.exe is built in, or install 7-Zip")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dest", nargs="?", default="data")
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    args = ap.parse_args()
    classes = yaml.safe_load(Path(args.config).read_text())["classes"]
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    rar = dest / "UCF101.rar"
    if not rar.exists():
        print(f"Downloading {URL} -> {rar}")
        download(URL, rar)
    cmd = extract_cmd(rar, dest, classes)
    print(f"Extracting {len(classes)} classes with {Path(cmd[0]).name}")
    subprocess.run(cmd, check=True)
    for c in classes:
        n = len(list((dest / "UCF-101" / c).glob("*.avi")))
        print(f"{c:<18} {n} videos")
        if n == 0:
            sys.exit(f"No videos extracted for {c}")


if __name__ == "__main__":
    main()
