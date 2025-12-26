from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from liberty.parser import parse_liberty


# -----------------------------
# Utilities (robust getters)
# -----------------------------

def get_attr(obj: Any, name: str, default: Any = None) -> Any:
    """Try the public API first; fallback gracefully."""
    if hasattr(obj, "get_attribute"):
        try:
            v = obj.get_attribute(name)
            if v is None:
                return default
                # Normalize liberty-parser types early (EscapedString etc.)
            if not isinstance(v, (str, int, float, bool)) and v is not None:
                v = str(v)
            return v
        except Exception:
            pass
    # fallback: some parsers store in dict-like
    for k in ("attributes", "attrs", "_attributes", "__dict__"):
        if hasattr(obj, k):
            try:
                d = getattr(obj, k)
                if isinstance(d, dict) and name in d:
                    return d[name]
            except Exception:
                pass
    return default


def get_groups(obj: Any, gname: str) -> List[Any]:
    if hasattr(obj, "get_groups"):
        try:
            return obj.get_groups(gname) or []
        except Exception:
            return []
    return []


def get_first_group(obj: Any, gname: str) -> Optional[Any]:
    gs = get_groups(obj, gname)
    return gs[0] if gs else None


def safe_args0(obj: Any) -> Optional[str]:
    try:
        return obj.args[0] if hasattr(obj, "args") and obj.args else None
    except Exception:
        return None


# -----------------------------
# Table parsing helpers
# -----------------------------

_num_re = re.compile(r"""
    [+-]?
    (?:
        (?:\d+\.\d*)|(?:\d*\.\d+)|(?:\d+)
    )
    (?:[eE][+-]?\d+)?
""", re.VERBOSE)


def parse_num_list(s: str) -> List[float]:
    if s is None:
        return []
    # strip surrounding quotes if any
    s = str(s).strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    return [float(x) for x in _num_re.findall(s)]


def extract_values_rows(values_raw: Any) -> List[List[float]]:
    """
    Liberty values often look like:
      values("0.1, 0.2, 0.3", "0.4, 0.5, 0.6");
    We convert it into a 2D float matrix (rows).
    """
    if values_raw is None:
        return []
    s = str(values_raw)

    # Capture quoted strings as rows
    rows_str = re.findall(r'"([^"]*)"', s)
    if rows_str:
        return [parse_num_list(r) for r in rows_str]

    # Fallback: parse all numbers as a single row
    flat = parse_num_list(s)
    return [flat] if flat else []


def extract_index_call(table_obj: Any, name: str) -> List[float]:
    """
    index_1 and index_2 may be stored either as attributes or as subgroups:
      index_1("...");  OR  index_1 : "...";
    We try both.
    """
    v = get_attr(table_obj, name, None)
    if v is not None:
        return parse_num_list(v)

    g = get_first_group(table_obj, name)
    if g is not None:
        # usually args[0] is the quoted numeric list string
        a0 = safe_args0(g)
        if a0 is not None:
            return parse_num_list(a0)
    return []


def extract_values_call(table_obj: Any) -> List[List[float]]:
    """
    values may be in attribute or subgroup.
    """
    v = get_attr(table_obj, "values", None)
    if v is not None:
        return extract_values_rows(v)

    g = get_first_group(table_obj, "values")
    if g is not None:
        # values("...", "...") usually ends up in args[0] (implementation-dependent)
        # If args has multiple, join them.
        try:
            if hasattr(g, "args") and g.args:
                joined = ", ".join(str(x) for x in g.args)
                return extract_values_rows(joined)
        except Exception:
            pass
        a0 = safe_args0(g)
        if a0 is not None:
            return extract_values_rows(a0)

    return []


def extract_table(table_obj: Any) -> Dict[str, Any]:
    """
    Extract a Liberty lookup table group:
      cell_rise(template) { index_1... index_2... values... }
    """
    template = safe_args0(table_obj)  # many parsers store the template name as args[0]
    idx1 = extract_index_call(table_obj, "index_1")
    idx2 = extract_index_call(table_obj, "index_2")
    values = extract_values_call(table_obj)

    return {
        "template": template,
        "index_1": idx1,
        "index_2": idx2,
        "values": values,   # 2D list
    }


# -----------------------------
# Domain extraction
# -----------------------------

TIMING_TABLES = [
    "cell_rise", "cell_fall",
    "rise_transition", "fall_transition",
    "rise_constraint", "fall_constraint",
    "setup_rise", "setup_fall", "hold_rise", "hold_fall",
    "recovery_rise", "recovery_fall", "removal_rise", "removal_fall",
]

POWER_TABLES = ["rise_power", "fall_power"]


def extract_timing(timing_obj: Any) -> Dict[str, Any]:
    d: Dict[str, Any] = {
        "related_pin": get_attr(timing_obj, "related_pin"),
        "timing_type": get_attr(timing_obj, "timing_type"),
        "timing_sense": get_attr(timing_obj, "timing_sense"),
        "when": get_attr(timing_obj, "when"),
        "tables": {},
    }
    for tname in TIMING_TABLES:
        for tbl in get_groups(timing_obj, tname):
            d["tables"][tname] = extract_table(tbl)
    return d


def extract_internal_power(ip_obj: Any) -> Dict[str, Any]:
    d: Dict[str, Any] = {
        "related_pin": get_attr(ip_obj, "related_pin"),
        "when": get_attr(ip_obj, "when"),
        "tables": {},
    }
    for tname in POWER_TABLES:
        for tbl in get_groups(ip_obj, tname):
            d["tables"][tname] = extract_table(tbl)
    return d


def extract_pin(pin_obj: Any) -> Dict[str, Any]:
    pin_name = safe_args0(pin_obj)

    pin_data: Dict[str, Any] = {
        "name": pin_name,
        "direction": get_attr(pin_obj, "direction"),
        "capacitance": get_attr(pin_obj, "capacitance"),
        "rise_capacitance": get_attr(pin_obj, "rise_capacitance"),
        "fall_capacitance": get_attr(pin_obj, "fall_capacitance"),
        "max_capacitance": get_attr(pin_obj, "max_capacitance"),
        "function": get_attr(pin_obj, "function"),
        "three_state": get_attr(pin_obj, "three_state"),
        "timing": [],
        "internal_power": [],
    }

    for t in get_groups(pin_obj, "timing"):
        pin_data["timing"].append(extract_timing(t))

    for ip in get_groups(pin_obj, "internal_power"):
        pin_data["internal_power"].append(extract_internal_power(ip))

    return pin_data


def extract_leakage(cell_obj: Any) -> Dict[str, Any]:
    leak: Dict[str, Any] = {
        "cell_leakage_power": get_attr(cell_obj, "cell_leakage_power"),
        "leakage_power": [],
    }
    # leakage_power() groups (conditional)
    for lp in get_groups(cell_obj, "leakage_power"):
        leak["leakage_power"].append({
            "when": get_attr(lp, "when"),
            "value": get_attr(lp, "value"),
            "related_pg_pin": get_attr(lp, "related_pg_pin"),
        })
    # remove empty list if none
    if not leak["leakage_power"]:
        leak.pop("leakage_power", None)
    return leak


def extract_cell(cell_obj: Any) -> Dict[str, Any]:
    cell_name = safe_args0(cell_obj)

    cell_data: Dict[str, Any] = {
        "name": cell_name,
        "area": get_attr(cell_obj, "area"),
        "cell_footprint": get_attr(cell_obj, "cell_footprint"),
        "leakage": extract_leakage(cell_obj),
        "pins": {},
    }

    for pin in get_groups(cell_obj, "pin"):
        p = extract_pin(pin)
        if p["name"] is not None:
            cell_data["pins"][p["name"]] = p

    return cell_data


# -----------------------------
# Cache / Output
# -----------------------------

def project_root() -> Path:
    # Assume this script is placed somewhere inside the project; root = parent of script.
    return Path(__file__).resolve().parent

def to_jsonable(x: Any) -> Any:
    """
    Recursively convert objects into JSON-serializable types.
    Handles liberty-parser types like EscapedString by casting to str.
    """
    # Fast path for primitives
    if x is None or isinstance(x, (str, int, float, bool)):
        return x

    # bytes -> string (safe)
    if isinstance(x, (bytes, bytearray)):
        try:
            return x.decode("utf-8", errors="replace")
        except Exception:
            return str(x)

    # dict
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            # keys must be strings in JSON; be safe
            out[str(k)] = to_jsonable(v)
        return out

    # list/tuple/set
    if isinstance(x, (list, tuple, set)):
        return [to_jsonable(v) for v in x]

    # liberty-parser custom string types (e.g., EscapedString) or any custom object
    # If it behaves like a string, str(x) is what you want.
    try:
        s = str(x)
        # If str(x) gives something meaningful (not default repr), use it.
        # Even if it is a repr, it's still serializable and lets you debug.
        return s
    except Exception:
        # Last resort: represent with class name
        return {"__type__": type(x).__name__}

def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, ensure_ascii=False, indent=2)


def analyze_lib(file_path: str, force_reparse: bool = False) -> Dict[str, Any]:
    file_path = str(file_path)
    root = project_root()
    out_dir = root / "../out"
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_path = out_dir / "lib_cache.json"
    if cache_path.exists() and not force_reparse:
        print(f"[Cache] Found existing cache: {cache_path}")
        print("[Cache] Loading parsed data from cache (use force_reparse=True to re-parse).")
        with cache_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    print(f"[Parse] Parsing Liberty file: {file_path} ...")
    text = Path(file_path).read_text(encoding="utf-8", errors="ignore")
    library = parse_liberty(text)

    lib_name = safe_args0(library)
    print(f"[Info] Library name: {lib_name}")

    cells = get_groups(library, "cell")
    print(f"[Info] Found {len(cells)} cells.\n")

    # Build database
    db: Dict[str, Any] = {
        "library_name": lib_name,
        "source_file": file_path,
        "cells": {},
    }

    for cell in cells:
        c = extract_cell(cell)
        if c["name"] is not None:
            db["cells"][c["name"]] = c

    # Persist outputs
    write_json(out_dir / "lib_cache.json", db)

    # Optional: also write each cell into its own file for fast random access
    cells_dir = out_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    for cname, cinfo in db["cells"].items():
        # make filename safe
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", cname)
        write_json(cells_dir / f"{safe}.json", cinfo)

    # Write a small human-readable summary
    summary_lines = [
        f"Library: {lib_name}",
        f"Source : {file_path}",
        f"Cells  : {len(db['cells'])}",
        f"Cache  : {cache_path}",
        f"Cells dir: {cells_dir}",
        "",
        "Sample cells (first 5):",
    ]
    for cname in list(db["cells"].keys())[:5]:
        c = db["cells"][cname]
        pins = c.get("pins", {})
        leak = c.get("leakage", {})
        summary_lines.append(
            f"  - {cname} | area={c.get('area')} | pins={len(pins)} | cell_leakage_power={leak.get('cell_leakage_power')}"
        )

    (out_dir / "summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    # Example English console preview (first 5 cells)
    for cname in list(db["cells"].keys())[:5]:
        c = db["cells"][cname]
        print(f"Cell: {cname} (area: {c.get('area')})")
        pin_names = list((c.get("pins") or {}).keys())
        print(f"  - Pins: {', '.join(pin_names)}")
        if "ZN" in (c.get("pins") or {}):
            print(f"  - Function (ZN): {c['pins']['ZN'].get('function')}")
        print("-" * 40)

    print(f"\n[Done] All extracted data has been saved to: {out_dir}")
    print(f"       - Cache: {cache_path}")
    print(f"       - Per-cell JSON: {cells_dir}/")
    print(f"       - Summary: {out_dir / 'summary.txt'}")

    return db


if __name__ == "__main__":
    # Update this path to your project layout
    file_name = "data/NangateOpenCellLibrary_slow_ccs.lib"
    analyze_lib(file_name, force_reparse=False)
