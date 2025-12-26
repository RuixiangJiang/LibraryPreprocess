#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute per-gate (cell) estimated leakage power and internal power
from cached liberty-parser outputs under out/cells/*.json.

Assumptions (no VCD):
- Each input pin toggles with probability p (default 0.5).
- Table lookup uses index_1 and index_2 at a configurable fraction position
  (default: first 1/3 -> --index-frac 0.3333).
- Internal power per internal_power entry approximated as mean(rise_power, fall_power)
  at the chosen (idx1, idx2), then multiplied by toggle probability.

Outputs:
- out/power_estimates.csv
- out/power_estimates.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# -----------------------------
# Helpers
# -----------------------------

def to_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    s = str(x).strip()
    if not s:
        return None
    # Strip quotes if any
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1].strip()
    try:
        return float(s)
    except Exception:
        return None


def clamp(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else hi if v > hi else v


def pick_index(length: int, frac: float) -> int:
    """
    Pick an index position based on fraction in [0,1].
    frac=0.333 with length=9 -> int(floor(0.333*(8))) = 2 (0-based)
    """
    if length <= 0:
        return 0
    frac = 0.0 if frac < 0 else 1.0 if frac > 1 else frac
    return int(math.floor(frac * (length - 1)))


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# -----------------------------
# Leakage estimation
# -----------------------------

def estimate_leakage_power(cell: Dict[str, Any]) -> Tuple[Optional[float], str]:
    """
    Returns (leakage_value, source)
    Preference:
      1) mean(leakage_power[].value) if present and parseable
      2) cell_leakage_power
      3) None
    """
    leak = cell.get("leakage") or {}

    # conditional leakage entries
    lp = leak.get("leakage_power")
    if isinstance(lp, list) and lp:
        vals = []
        for item in lp:
            v = to_float((item or {}).get("value"))
            if v is not None:
                vals.append(v)
        if vals:
            return (sum(vals) / len(vals), "mean(leakage_power[].value)")

    v = to_float(leak.get("cell_leakage_power"))
    if v is not None:
        return (v, "cell_leakage_power")

    return (None, "missing")


# -----------------------------
# Internal power estimation
# -----------------------------

def table_lookup_power(table: Dict[str, Any], frac: float) -> Optional[float]:
    """
    table example:
      {
        "template": "...",
        "index_1": [...],
        "index_2": [...],
        "values": [[...], [...], ...]
      }

    We'll pick idx1 and idx2 by fraction, then return values[idx1][idx2].
    If shape is weird, we clamp.
    """
    if not isinstance(table, dict):
        return None
    idx1 = table.get("index_1") or []
    idx2 = table.get("index_2") or []
    values = table.get("values")

    if not isinstance(values, list) or not values:
        return None
    if not isinstance(values[0], list) or not values[0]:
        return None

    r = pick_index(len(idx1) if idx1 else len(values), frac)
    c = pick_index(len(idx2) if idx2 else len(values[0]), frac)

    r = clamp(r, 0, len(values) - 1)
    c = clamp(c, 0, len(values[r]) - 1)

    v = values[r][c]
    return to_float(v)


def estimate_internal_power(cell: Dict[str, Any], frac: float, toggle_prob: float) -> Tuple[float, Dict[str, Any]]:
    """
    For every pin's internal_power entries:
      internal_power_entry ≈ mean(rise_power, fall_power) at (idx1, idx2)
      multiply by toggle_prob
    Then sum across all entries.
    """
    pins = cell.get("pins") or {}
    total = 0.0

    debug: Dict[str, Any] = {
        "used_entries": 0,
        "skipped_entries": 0,
        "per_pin_entries": {},
    }

    for pin_name, pin in pins.items():
        ip_list = (pin or {}).get("internal_power") or []
        if not isinstance(ip_list, list):
            continue

        pin_used = 0
        pin_skipped = 0

        for ip in ip_list:
            tables = (ip or {}).get("tables") or {}
            rise_tbl = tables.get("rise_power")
            fall_tbl = tables.get("fall_power")

            rise_v = table_lookup_power(rise_tbl, frac) if rise_tbl else None
            fall_v = table_lookup_power(fall_tbl, frac) if fall_tbl else None

            if rise_v is None and fall_v is None:
                pin_skipped += 1
                debug["skipped_entries"] += 1
                continue

            if rise_v is None:
                base = fall_v
            elif fall_v is None:
                base = rise_v
            else:
                base = 0.5 * (rise_v + fall_v)

            # Apply toggle probability
            contrib = float(base) * float(toggle_prob)
            total += contrib

            pin_used += 1
            debug["used_entries"] += 1

        if pin_used or pin_skipped:
            debug["per_pin_entries"][pin_name] = {"used": pin_used, "skipped": pin_skipped}

    return total, debug


# -----------------------------
# Main
# -----------------------------

def compute_all(out_dir: Path, frac: float, toggle_prob: float) -> List[Dict[str, Any]]:
    cells_dir = out_dir / "cells"
    if not cells_dir.exists():
        raise FileNotFoundError(f"Missing directory: {cells_dir} (did you run the cache/export step?)")

    results: List[Dict[str, Any]] = []

    for cell_path in sorted(cells_dir.glob("*.json")):
        cell = read_json(cell_path)
        name = cell.get("name") or cell_path.stem

        leak_v, leak_src = estimate_leakage_power(cell)
        internal_v, internal_dbg = estimate_internal_power(cell, frac=frac, toggle_prob=toggle_prob)

        rec = {
            "cell": name,
            "area": to_float(cell.get("area")),
            "leakage_power": leak_v,
            "leakage_source": leak_src,
            "internal_power_est": internal_v,
            "toggle_prob": toggle_prob,
            "index_frac": frac,
            "total_power_est": (internal_v + (leak_v or 0.0)),
            "internal_debug": internal_dbg,  # keep for troubleshooting; remove if too large
            "source_file": str(cell_path),
        }
        results.append(rec)

    # sort by total desc
    results.sort(key=lambda r: (r["total_power_est"] if r["total_power_est"] is not None else -1.0), reverse=True)
    return results


def write_outputs(out_dir: Path, results: List[Dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # JSON
    write_json(out_dir / "power_estimates.json", results)

    # CSV (without internal_debug to keep it small)
    csv_path = out_dir / "power_estimates.csv"
    fields = ["cell", "area", "leakage_power", "leakage_source", "internal_power_est", "total_power_est", "toggle_prob", "index_frac"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k) for k in fields})


def main() -> int:
    ap = argparse.ArgumentParser(description="Estimate per-gate internal/leakage power from out/cells/*.json")
    ap.add_argument("--out-dir", default="out", help="Project output directory containing cells/ (default: out)")
    ap.add_argument("--index-frac", type=float, default=1.0/3.0,
                    help="Index pick fraction for both index_1 and index_2 in [0,1] (default: 0.3333)")
    ap.add_argument("--toggle-prob", type=float, default=0.5,
                    help="Assumed toggle probability per related input (default: 0.5)")
    ap.add_argument("--top", type=int, default=10, help="Show top N cells in console (default: 10)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    results = compute_all(out_dir, frac=args.index_frac, toggle_prob=args.toggle_prob)
    write_outputs(out_dir, results)

    print(f"[Done] Wrote: {out_dir / 'power_estimates.json'}")
    print(f"[Done] Wrote: {out_dir / 'power_estimates.csv'}")
    print("")
    print(f"Top {min(args.top, len(results))} cells by total_power_est:")
    for r in results[: args.top]:
        print(f"  {r['cell']:<20s} total={r['total_power_est']:.6g}  "
              f"internal={r['internal_power_est']:.6g}  leakage={(r['leakage_power'] or 0.0):.6g}  "
              f"(idx_frac={r['index_frac']:.3f}, toggle={r['toggle_prob']:.2f})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
