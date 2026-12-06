#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check sm70/csrc/flash_v100/PROVENANCE.md against the tree.

Files (`new path | source path | status | lines | sha256`): the new file's
`wc -l` and sha256 match the record.
Definitions (`new file | definition | lines | status | sha256`), if the doc
has that table: sha256 of the new file's `lines` (joined with "\\n") matches.
Every file under sm70/csrc/flash_v100 (except PROVENANCE.md) needs a file row.

  sm70/tools/check_flash_v100_provenance.py
Exit status: 0 = all good, 1 = mismatch, 2 = parse error.
"""

from __future__ import annotations

import hashlib
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
TREE = REPO / "sm70/csrc/flash_v100"
PROVENANCE = TREE / "PROVENANCE.md"
FILE_COLUMNS = ["new path", "source path", "status", "lines", "sha256"]
DEF_COLUMNS = ["new file", "definition", "lines", "status", "sha256"]
FILE_STATUSES = ("verbatim", "trimmed", "adapted", "new")
DEF_STATUSES = ("verbatim", "trimmed", "adapted", "new")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def wc_l(path: pathlib.Path) -> int:
    return path.read_bytes().count(b"\n")


def parse_table(text: str, columns: list[str]) -> list[dict[str, str]]:
    rows = []
    header = None
    for line in text.splitlines():
        if not line.startswith("|"):
            header = None
            continue
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if header is None:
            if cells[: len(columns)] == columns:
                header = cells
            continue
        if set(line.replace("|", "").strip()) <= set("-: "):
            continue
        rows.append(dict(zip(header, cells)))
    return rows


def line_block(path: pathlib.Path, span: str) -> list[str]:
    a, b = (int(x) for x in span.split("-"))
    return path.read_text().split("\n")[a - 1 : b]


def main() -> int:
    text = PROVENANCE.read_text()
    files = parse_table(text, FILE_COLUMNS)
    defs = parse_table(text, DEF_COLUMNS)
    if not files:
        print(f"no provenance rows parsed from {PROVENANCE}", file=sys.stderr)
        return 2

    errors: list[str] = []
    listed = set()
    for r in files:
        new = REPO / r["new path"]
        listed.add(new)
        status = r["status"]
        if status not in FILE_STATUSES:
            errors.append(f"bad status {status!r} for {r['new path']}")
        if not new.is_file():
            errors.append(f"missing: {r['new path']}")
            continue
        if str(wc_l(new)) != r["lines"]:
            errors.append(f"lines {r['new path']}: {wc_l(new)} != {r['lines']}")
        if sha256_bytes(new.read_bytes()) != r["sha256"]:
            errors.append(f"sha256 {r['new path']}: tree differs from record")

    for r in defs:
        new = REPO / r["new file"]
        where = f"{r['new file']}:{r['definition']}"
        if r["status"] not in DEF_STATUSES:
            errors.append(f"bad status {r['status']!r} for {where}")
        if not new.is_file():
            errors.append(f"missing: {r['new file']}")
            continue
        block = line_block(new, r["lines"])
        if sha256_bytes("\n".join(block).encode()) != r["sha256"]:
            errors.append(f"sha256 {where} ({r['lines']}): tree differs from record")

    on_disk = {p for p in TREE.rglob("*") if p.is_file()}
    on_disk.discard(PROVENANCE)
    for p in sorted(on_disk - listed):
        errors.append(f"no provenance row: {p.relative_to(REPO)}")

    for e in errors:
        print(e)
    verbatim = sum(r["status"] == "verbatim" for r in defs)
    print(
        f"{len(files)} files, {len(defs)} definitions ({verbatim} verbatim): "
        f"{'OK' if not errors else f'{len(errors)} problem(s)'}"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
