#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check sm70/csrc/turbomind/PROVENANCE.md against the tree.

For every row of the files table (`new path | source path | status | lines |
sha256`):
  * the new file exists and its `wc -l` matches the recorded count;
  * verbatim rows: sha256(new file) == recorded sha256.
It also fails if a file under sm70/csrc/turbomind (or another listed path)
has no row.

  sm70/tools/check_turbomind_provenance.py
Exit status: 0 = all good, 1 = mismatch, 2 = parse error.
"""

from __future__ import annotations

import hashlib
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
PROVENANCE = REPO / "sm70/csrc/turbomind/PROVENANCE.md"
TREE = REPO / "sm70/csrc/turbomind"
EXTRA = [REPO / "sm70/csrc/sm70_tile_runtime_signal.cuh"]
COLUMNS = ["new path", "source path", "status", "lines", "sha256"]


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wc_l(path: pathlib.Path) -> int:
    return path.read_bytes().count(b"\n")


def parse_rows(text: str) -> list[dict[str, str]]:
    rows = []
    header = None
    for line in text.splitlines():
        if not line.startswith("|"):
            header = None
            continue
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if header is None:
            if cells[: len(COLUMNS)] == COLUMNS:
                header = cells
            continue
        if set(line.replace("|", "").strip()) <= set("-: "):
            continue
        rows.append(dict(zip(header, cells)))
    return rows


def main() -> int:
    rows = parse_rows(PROVENANCE.read_text())
    if not rows:
        print(f"no provenance rows parsed from {PROVENANCE}", file=sys.stderr)
        return 2

    errors: list[str] = []
    listed = set()
    for r in rows:
        new = REPO / r["new path"]
        listed.add(new)
        status = r["status"]
        if not new.is_file():
            errors.append(f"missing: {r['new path']}")
            continue
        if str(wc_l(new)) != r["lines"]:
            errors.append(f"lines {r['new path']}: {wc_l(new)} != {r['lines']}")
        if status == "verbatim" and sha256(new) != r["sha256"]:
            errors.append(f"sha256 {r['new path']}: tree differs from record")
        if status not in ("verbatim", "trimmed", "rewritten", "new", "external"):
            errors.append(f"bad status {status!r} for {r['new path']}")

    on_disk = {p for p in TREE.rglob("*") if p.is_file()} | {
        p for p in EXTRA if p.is_file()
    }
    on_disk.discard(PROVENANCE)
    for p in sorted(on_disk - listed):
        errors.append(f"no provenance row: {p.relative_to(REPO)}")

    for e in errors:
        print(e)
    verbatim = sum(r["status"] == "verbatim" for r in rows)
    print(
        f"{len(rows)} rows ({verbatim} verbatim): "
        f"{'OK' if not errors else f'{len(errors)} problem(s)'}"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
