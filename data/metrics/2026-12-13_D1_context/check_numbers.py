#!/usr/bin/env python3
"""Checks RESULTS.md against the files its numbers come from.

The tables in the document are made by the scripts in this folder (training.py, g2.py, g3_summary.py,
criteria.py, curve.py, alpha.py, train/g3_scale_table.py) and sit in it between two comments that name their
file (<!-- g2.md --> ... <!-- /g2.md -->); this script checks that every block is its file as the file is now,
and the numbers the prose quotes against the JSON the scripts wrote (training.json, g2.json, g3_summary.json,
criteria.json, weights.json, curve.json, alpha.json), the evaluations of experiment 0, and the job files.
With --write it puts the tables into the document as the files have them now.

    python3 check_numbers.py            # from anywhere; the last line must be "MISSING: 0"
    python3 check_numbers.py --write    # after the table scripts ran
"""
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLOCKS = ("training.md", "g2.md", "g3_summary.md", "criteria.md", "curve.md", "alpha.md", "scale_table.md")
doc = (HERE / "RESULTS.md").read_text()
L = [l.replace("\u2212", "-") for l in doc.splitlines()]
D = doc.replace("\u2212", "-")                                    # the prose is checked on this one
missing = []


def sgn(v, d=3):
    return "%+.*f" % (d, v)


def num(v, d=3):
    return "%.*f" % (d, v)


def check(where, text, *tokens):
    miss = [t for t in tokens if t not in text]
    if miss:
        missing.append((where, miss))


def render(text):
    """The document with every table block replaced by its file's content."""
    for name in BLOCKS:
        path = HERE / name
        pattern = re.compile(r"(<!-- " + re.escape(name) + r" -->\n).*?(\n<!-- /" + re.escape(name) + r" -->)", re.S)
        if pattern.search(text) and path.is_file():
            text = pattern.sub(lambda m: m.group(1) + path.read_text().rstrip("\n") + m.group(2), text)
    return text


if "--write" in sys.argv:
    (HERE / "RESULTS.md").write_text(render(doc))
    print("tables written")
    sys.exit(0)

rendered = render(doc)
for name in BLOCKS:
    if f"<!-- {name} -->" in doc and f"<!-- {name} -->\n" + (HERE / name).read_text().rstrip("\n") + f"\n<!-- /{name} -->" not in doc:
        missing.append((f"table {name}", ["the block differs from the file: run with --write"]))
if (HERE / "RESULTS.md").read_text() != rendered and not any(m[0].startswith("table ") for m in missing):
    missing.append(("tables", ["the document differs from its rendering"]))
