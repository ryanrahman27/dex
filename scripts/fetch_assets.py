"""Fetch just the pinned Taku subdirectory. Verify every Git blob before installation."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / "assets" / "dyna_taku"
REVISION = "c78175e250ba36b0c131b8886bdce64eb77bb22a"
BASE = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REVISION}/dyna_taku"


def blob(data):
    return sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def fetch(item):
    path, digest = item
    dest = ROOT / path
    if not dest.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Invalid asset path")
    if dest.is_file() and blob(dest.read_bytes()) == digest:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urlopen(f"{BASE}/{path}", timeout=45) as response:
                data = response.read()
            if blob(data) != digest:
                raise ValueError(f"Upstream checksum mismatch for {path}")
            temp = dest.with_suffix(dest.suffix + ".part")
            temp.write_bytes(data)
            temp.replace(dest)
            return
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(__file__).with_name("assets.json").read_text())
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, manifest.items()))
    print(f"Verified {len(manifest)} Taku files at {REVISION}. Model license: Apache-2.0.")
