"""Fetch two credited CC BY records from the artist. Run explicitly to enable the live demo."""

import hashlib
import urllib.parse
import urllib.request
from pathlib import Path

RECORDS = [
    (
        "Enter the Party",
        "USUAN1100240",
        "a89614fdca2512e20b9b5dc1b357a8ce740be3c88d1b0b31958e2a80bdb8292d",
    ),
    (
        "EDM Detection Mode",
        "USUAN1500026",
        "746f7b1d4dad9c949a67bc063e0ca79da34452c69cd98f4ab9c16a712e92e951",
    ),
]
ROOT = Path(__file__).resolve().parents[1] / "assets" / "records"


def fetch():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, isrc, digest in RECORDS:
        url = (
            "https://incompetech.com/music/royalty-free/mp3-royaltyfree/"
            + urllib.parse.quote(name)
            + ".mp3"
        )
        dest = ROOT / (isrc + ".mp3")
        if dest.exists():
            data = dest.read_bytes()
        else:
            with urllib.request.urlopen(url, timeout=60) as stream:
                data = stream.read(32 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Review unexpected track checksum for " + name)
        if not dest.exists():
            dest.write_bytes(data)
        print(
            name,
            "by Kevin MacLeod (incompetech.com) under https://creativecommons.org/licenses/by/4.0/",
        )
        print(dest)


if __name__ == "__main__":
    fetch()
