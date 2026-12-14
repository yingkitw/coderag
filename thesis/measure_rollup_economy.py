#!/usr/bin/env python3
"""Rollup context-economy measurement (thesis Section 6.3, H3).

Reads the dogfood index (.coderag/index.db) of the repository root and
compares, for every outline node that has children, the byte size of its
stored rollup against the byte size of the source span the node describes.

Usage (from the repository root, after `cargo run -p coderag-cli -- index`):

    python3 thesis/measure_rollup_economy.py
"""
import sqlite3
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
db_path = ROOT / ".coderag" / "index.db"
if not db_path.exists():
    sys.exit("index not found; run `cargo run -p coderag-cli -- index` first")

db = sqlite3.connect(db_path)
rows = db.execute(
    "SELECT path, id, parent_id, kind, start_line, end_line, rollup "
    "FROM outline_nodes"
).fetchall()

parents = {r[1]: r for r in rows}
children = {}
for r in rows:
    children.setdefault(r[2], []).append(r[1])

ratios = []
file_ratios = []
total_rollup = 0
total_span = 0
measured = 0

for nid, (path, _id, pid, kind, sl, el, rollup) in parents.items():
    if nid not in children:
        continue  # leaves carry no rollup value to measure
    try:
        lines = (ROOT / path).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    except OSError:
        continue
    span_bytes = sum(len(line.encode()) for line in lines[sl - 1 : el])
    rollup_bytes = len(rollup.encode())
    if span_bytes == 0 or rollup_bytes == 0:
        continue
    measured += 1
    total_rollup += rollup_bytes
    total_span += span_bytes
    ratios.append(rollup_bytes / span_bytes)
    if pid is None or kind == "file":
        file_bytes = sum(len(line.encode()) for line in lines)
        if file_bytes:
            file_ratios.append(rollup_bytes / file_bytes)

print(f"parent nodes measured : {measured}")
print(f"total rollup bytes    : {total_rollup}")
print(f"total span bytes      : {total_span}")
print(f"aggregate ratio       : {total_rollup / total_span:.3f}")
print(f"aggregate compression : {(1 - total_rollup / total_span) * 100:.1f}%")
print(f"per-node ratio median : {statistics.median(ratios):.3f}")
if file_ratios:
    print(f"file-level ratio med. : {statistics.median(file_ratios):.3f}  (n={len(file_ratios)})")
