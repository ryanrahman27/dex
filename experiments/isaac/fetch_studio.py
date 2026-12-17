"""Download the two CC0 Poly Haven assets and check the exact bytes used in this scene."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

FILES = {
    "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/studio_small_09_2k.hdr": "36724313c0fc66dab126ff90f081b85a0b1ef47be65eda1417bd20b033f0573f",
    "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/wood_table_001/wood_table_001_diff_2k.jpg": "63ae5cd186197b40f18bc020fe2b652bb08df4d9fc6240c6cbf8a7e3bc32c096",
}
if __name__ == "__main__":
    dest = Path("assets/studio")
    dest.mkdir(exist_ok=True, parents=True)
    for url, digest in FILES.items():
        file = dest / url.split("/")[-1]
        if file.exists() and sha256(file.read_bytes()).hexdigest() == digest:
            continue
        with urlopen(url, timeout=90) as response:
            data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError("Unexpected content for " + str(file))
        file.write_bytes(data)
        print("Verified", file)
