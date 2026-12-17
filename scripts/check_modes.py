#!/usr/bin/env python
"""
List every FIDES run (Step 22 report) that compared more than one evidence-route training mode,
with each mode's validation and test accuracy and the mode chosen on validation.
Reads evidence_report.md only; changes nothing.

Usage (from D:\\FIDES):  python check_modes.py outputs
"""
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
MODES = ("| soft", "| hard", "| intervention-aware")
found = 0
for rep in sorted(root.rglob("evidence_report.md")):
    text = rep.read_text(encoding="utf-8", errors="replace")
    head = text.split("## 2", 1)[0]  # section 1 only (the mode table)
    hdr = next((l for l in head.splitlines() if l.startswith("| Mode")), None)
    rows = [l for l in head.splitlines() if l.startswith(MODES)]
    if len(rows) < 2:
        continue
    found += 1
    cols = [c.strip() for c in hdr.strip("|").split("|")] if hdr else []
    split = next((l for l in text.splitlines() if l.startswith("Routing:") or "Split " in l), "").strip()
    print(f"\n{rep.parent}\n  {split[:160]}")
    for r in rows:
        cells = [c.strip() for c in r.strip("|").split("|")]
        d = dict(zip(cols, cells))
        print(f"  {cells[0]:<40} val {d.get('Val', '?'):>6}  test {d.get('Test', '?'):>6}  "
              f"VAL interv. {d.get('VAL interv. before -> after', '?')}")
print(f"\n{found} run(s) compared more than one mode.")
