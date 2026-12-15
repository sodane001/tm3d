"""HYG v4.1 の恒星を札幌の夜空用に抜粋。ダウンロードは不要な実行時と分離。

python tools/make_stars.py path/to/hygdata_v41.csv
元データ https://github.com/astronexus/HYG-Database/tree/main/hyg/CURRENT
"""
import argparse
import csv
import hashlib
from pathlib import Path


CHECKSUM = "d9f69fd86bbf90a4e4d52b4c5c53eacfa6dfc0bfdef85bfd94f095e0bebe4ebd"
OUT = Path(__file__).resolve().parents[1] / "native" / "data" / "stars.tsv"
HEADER = """# Adapted from HYG Stellar Database v4.1, David Nash (Astronexus).
# https://github.com/astronexus/HYG-Database/tree/main/hyg/CURRENT
# Star data (original and excerpt) licensed under CC BY-SA 4.0.
# https://creativecommons.org/licenses/by-sa/4.0/
# Stars with apparent magnitude <= 8. Coordinates rounded, missing B-V set to 0.5.
# ra_hours_J2000\tdec_degrees_J2000\tmag\tB-V
"""


def extract(src, dst):
    with src.open("rb") as fh:
        if hashlib.file_digest(fh, "sha256").hexdigest() != CHECKSUM:
            raise ValueError("HYG v4.1 の hygdata_v41.csv を指定してください")
    with src.open(encoding="utf-8", newline="") as fh:
        rows = [(float(s["ra"]), float(s["dec"]), float(s["mag"]), float(s["ci"] or .5))
                for s in csv.DictReader(fh) if s["id"] != "0" and s["mag"] and float(s["mag"]) <= 8.]
    rows.sort(key=lambda row: row[2])
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="ascii", newline="\n") as fh:
        fh.write(HEADER)
        for ra, dec, mag, bv in rows:
            fh.write(f"{ra:.5f}\t{dec:.4f}\t{mag:.2f}\t{bv:.3f}\n")
    print(f"{len(rows):,} stars -> {dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    extract(args.source, args.out)
