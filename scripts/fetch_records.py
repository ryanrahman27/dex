"""Fetch credited CC BY records from the artist. Run explicitly to enable the live demo."""

import argparse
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
GENRES = [
    (
        "Cool Blast",
        "USUAN1100281",
        "731144eb7b076d06a19dd249d4683cf2213066a5661108267739d2d94d85c7c2",
    ),
    (
        "Dances and Dames",
        "USUAN1100595",
        "54d9b282e0340041458911c91810181639f05d87c6782e93aa2c3ac40708f006",
    ),
    (
        "Surf Inspector",
        "USUAN1100497",
        "c69ef3e0ee691201d8cef59952a25fc0f2330e98b3a48672e0f9d9e668501819",
    ),
    ("Hotrock", "USUAN1100201", "6cf9c8ae5270aab7793981d9dd834e18388cd3651cc0767aa7f63363d1641325"),
    ("Griphop", "USUAN1100413", "eb4d53bbf9a87461a5df7a5bc68ea56b45ccfa85bd37c55e3a97b737170e034e"),
    (
        "Carpe Diem",
        "USUAN1600023",
        "b6be2c037058349a3e53eb4410e079835ce6ef69f937e890fcb94548c55712ae",
    ),
    (
        "Gonna Start v2",
        "USUAN1400002",
        "ea7fe28a5a9642dbc58a3a67f4ce4980fd13a60e23969f4f04683a3367e429c2",
    ),
    (
        "Easy Jam",
        "USUAN1100245",
        "5e1b74b1d467f214042ab09b2e9d4065a43311d1f2f2a0abaf60cab2a5d7d41e",
    ),
    (
        "Realizer",
        "USUAN1900024",
        "6ec41cbd5fef962ec258492693c6cc050c6b27403dbbca1f42dd48af8eba409e",
    ),
    (
        "Your Call",
        "USUAN1500010",
        "0dd7f6592a0e66a234f9a2c0afc0ff5583e200bcb9aa2950e7b5bc4066a04041",
    ),
]
ROOT = Path(__file__).resolve().parents[1] / "assets" / "records"


def fetch(suite=False):
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, isrc, digest in RECORDS + (GENRES if suite else []):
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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        action="store_true",
        help="Include the ten additional records from the genre tests",
    )
    fetch(parser.parse_args().suite)
