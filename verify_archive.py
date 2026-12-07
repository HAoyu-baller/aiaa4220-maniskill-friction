"""Verify shipped archive files before CPU analysis or GPU replay.

Copy this file to the repository root and regenerate ARCHIVE_FILES.sha256 after
all release edits. Only the Python standard library is required.
"""
from pathlib import Path
import argparse
import hashlib
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = root / "ARCHIVE_FILES.sha256"
    failures = []
    count = 0
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        source = (root / relative).resolve()
        if not source.is_relative_to(root):
            failures.append(f"Outside archive root: {relative}")
            continue
        count += 1
        if not source.is_file():
            failures.append(f"Missing: {relative}")
            continue
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            failures.append(f"SHA-256 mismatch: {relative}")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        raise SystemExit(1)
    print(f"Verified {count} archived files against ARCHIVE_FILES.sha256.")


if __name__ == "__main__":
    main()
