#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Estimate per-gate (cell) internal and leakage power from out/cells/*.json

Improvements added:
- Only consider internal_power attached to OUTPUT pins (default; can disable)
- Group internal_power entries by related_pin
- Compute E[internal_power | related_pin] by weighting 'when' branches with probabilities,
  assuming independent inputs with P(0)=P(1)=0.5 (no VCD).
  * Exact by truth-table if #vars <= --max-enum-vars (default 12)
  * Monte Carlo otherwise (default --mc-samples 20000)
- Use rise/fall separately:
    P(rise)=P(fall)=toggle_prob/2 (default toggle_prob=0.5 => 0.25 each)
    contrib = rise_power * P(rise) + fall_power * P(fall)
    If only rise or only fall exists, assume the missing direction equals the existing one.

Outputs:
- out/power_estimates.json (includes debug)
- out/power_estimates.csv  (concise)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


# -----------------------------
# Basic helpers
# -----------------------------

def to_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    s = str(x).strip()
    if not s:
        return None
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1].strip()
    try:
        return float(s)
    except Exception:
        return None


def clamp(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else hi if v > hi else v


def pick_index(length: int, frac: float) -> int:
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
# Table lookup (index-frac)
# -----------------------------

def table_lookup_power(table: Dict[str, Any], frac: float) -> Optional[float]:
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

    return to_float(values[r][c])


# -----------------------------
# Boolean expression parsing for 'when'
# Supports: ! ~, &, |, ^, parentheses, postfix apostrophe (A' == !A)
# Variables: pin names like A1, B2, S, SE, etc.
# Constants: 0/1, true/false
# -----------------------------

@dataclass(frozen=True)
class Tok:
    kind: str  # "ID","NUM","OP","LP","RP","END"
    val: str


def _strip_quotes(s: str) -> str:
    s = (s or "").strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1].strip()
    return s


def tokenize_when(expr: str) -> List[Tok]:
    s = _strip_quotes(expr)
    out: List[Tok] = []
    i = 0
    n = len(s)

    def is_id_start(ch: str) -> bool:
        return ch.isalpha() or ch == "_" or ch == "\\"  # allow escaped names

    def is_id(ch: str) -> bool:
        return ch.isalnum() or ch in "._:$[]/\\"  # permissive

    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue

        # parentheses
        if ch == "(":
            out.append(Tok("LP", ch))
            i += 1
            continue
        if ch == ")":
            out.append(Tok("RP", ch))
            i += 1
            continue

        # operators (support &&, || as well)
        if ch in "!~&|^'":
            if ch == "&" and i + 1 < n and s[i + 1] == "&":
                out.append(Tok("OP", "&"))
                i += 2
                continue
            if ch == "|" and i + 1 < n and s[i + 1] == "|":
                out.append(Tok("OP", "|"))
                i += 2
                continue
            out.append(Tok("OP", ch))
            i += 1
            continue

        # numbers/const
        if ch.isdigit():
            j = i
            while j < n and s[j].isdigit():
                j += 1
            out.append(Tok("NUM", s[i:j]))
            i = j
            continue

        # identifiers
        if is_id_start(ch):
            j = i + 1
            while j < n and is_id(s[j]):
                j += 1
            out.append(Tok("ID", s[i:j]))
            i = j
            continue

        # unknown character -> skip (be robust)
        i += 1

    out.append(Tok("END", ""))
    return out


# AST
@dataclass
class Node:
    kind: str  # "VAR","CONST","NOT","AND","OR","XOR"
    val: Optional[str] = None
    left: Optional["Node"] = None
    right: Optional["Node"] = None


class WhenParser:
    def __init__(self, toks: List[Tok]):
        self.toks = toks
        self.i = 0

    def peek(self) -> Tok:
        return self.toks[self.i]

    def pop(self) -> Tok:
        t = self.toks[self.i]
        self.i += 1
        return t

    def parse(self) -> Node:
        node = self.parse_or()
        return node

    # precedence: OR lowest, then XOR, then AND, then unary
    def parse_or(self) -> Node:
        node = self.parse_xor()
        while self.peek().kind == "OP" and self.peek().val == "|":
            self.pop()
            rhs = self.parse_xor()
            node = Node("OR", left=node, right=rhs)
        return node

    def parse_xor(self) -> Node:
        node = self.parse_and()
        while self.peek().kind == "OP" and self.peek().val == "^":
            self.pop()
            rhs = self.parse_and()
            node = Node("XOR", left=node, right=rhs)
        return node

    def parse_and(self) -> Node:
        node = self.parse_unary()
        while self.peek().kind == "OP" and self.peek().val == "&":
            self.pop()
            rhs = self.parse_unary()
            node = Node("AND", left=node, right=rhs)
        return node

    def parse_unary(self) -> Node:
        t = self.peek()
        if t.kind == "OP" and t.val in ("!", "~"):
            self.pop()
            child = self.parse_unary()
            return Node("NOT", left=child)

        node = self.parse_primary()

        # postfix apostrophe: A' => NOT(A)
        while self.peek().kind == "OP" and self.peek().val == "'":
            self.pop()
            node = Node("NOT", left=node)

        return node

    def parse_primary(self) -> Node:
        t = self.peek()
        if t.kind == "LP":
            self.pop()
            node = self.parse_or()
            if self.peek().kind == "RP":
                self.pop()
            return node

        if t.kind == "NUM":
            self.pop()
            return Node("CONST", val="1" if t.val != "0" else "0")

        if t.kind == "ID":
            self.pop()
            low = t.val.lower()
            if low in ("true", "1"):
                return Node("CONST", val="1")
            if low in ("false", "0"):
                return Node("CONST", val="0")
            return Node("VAR", val=t.val)

        # fallback
        self.pop()
        return Node("CONST", val="0")


def collect_vars(node: Node, out: Set[str]) -> None:
    if node.kind == "VAR" and node.val is not None:
        out.add(node.val)
        return
    if node.left is not None:
        collect_vars(node.left, out)
    if node.right is not None:
        collect_vars(node.right, out)


def eval_node(node: Node, env: Dict[str, int]) -> int:
    k = node.kind
    if k == "CONST":
        return 1 if node.val == "1" else 0
    if k == "VAR":
        return int(env.get(node.val or "", 0))
    if k == "NOT":
        return 1 - eval_node(node.left, env)  # type: ignore[arg-type]
    if k == "AND":
        return eval_node(node.left, env) & eval_node(node.right, env)  # type: ignore[arg-type]
    if k == "OR":
        a = eval_node(node.left, env)  # type: ignore[arg-type]
        b = eval_node(node.right, env)  # type: ignore[arg-type]
        return 1 if (a | b) else 0
    if k == "XOR":
        return eval_node(node.left, env) ^ eval_node(node.right, env)  # type: ignore[arg-type]
    return 0


def when_probability(
    when_expr: str,
    max_enum_vars: int = 12,
    mc_samples: int = 20000,
    rng: Optional[random.Random] = None,
) -> Tuple[float, int, str]:
    """
    Return (probability, n_vars, method)
    - Exact by enumeration if n_vars <= max_enum_vars
    - Monte Carlo otherwise
    """
    expr = _strip_quotes(when_expr).strip()
    if not expr:
        return (1.0, 0, "default")

    toks = tokenize_when(expr)
    ast = WhenParser(toks).parse()

    vars_set: Set[str] = set()
    collect_vars(ast, vars_set)
    vars_list = sorted(vars_set)
    n_vars = len(vars_list)

    if n_vars == 0:
        p = float(eval_node(ast, {}))
        return (p, 0, "const")

    if rng is None:
        rng = random.Random(0)

    if n_vars <= max_enum_vars:
        total = 1 << n_vars
        hit = 0
        env: Dict[str, int] = {}
        for mask in range(total):
            for i, v in enumerate(vars_list):
                env[v] = (mask >> i) & 1
            hit += eval_node(ast, env)
        return (hit / total, n_vars, "enum")

    # Monte Carlo
    hit = 0
    env = {}
    for _ in range(mc_samples):
        for v in vars_list:
            env[v] = 1 if rng.random() < 0.5 else 0
        hit += eval_node(ast, env)
    return (hit / mc_samples, n_vars, "mc")


# -----------------------------
# Internal power estimation
# -----------------------------

def entry_internal_contrib(ip_entry: Dict[str, Any], frac: float, toggle_prob: float) -> Optional[float]:
    """
    For one internal_power entry, compute expected contribution for a single related_pin,
    using rise/fall probabilities:
      P(rise)=P(fall)=toggle_prob/2

    contrib = rise_power * P(rise) + fall_power * P(fall)
    If only one direction exists, assume the other equals it (contrib = value * toggle_prob).
    """
    tables = (ip_entry or {}).get("tables") or {}
    rise_tbl = tables.get("rise_power")
    fall_tbl = tables.get("fall_power")

    rise_v = table_lookup_power(rise_tbl, frac) if rise_tbl else None
    fall_v = table_lookup_power(fall_tbl, frac) if fall_tbl else None

    pr = float(toggle_prob) / 2.0
    pf = float(toggle_prob) / 2.0

    if rise_v is None and fall_v is None:
        return None
    if rise_v is None:
        # assume rise == fall
        return float(fall_v) * float(toggle_prob)
    if fall_v is None:
        return float(rise_v) * float(toggle_prob)

    return float(rise_v) * pr + float(fall_v) * pf


def estimate_internal_power(
    cell: Dict[str, Any],
    frac: float,
    toggle_prob: float,
    output_pins_only: bool = True,
    max_enum_vars: int = 12,
    mc_samples: int = 20000,
    seed: int = 0,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """
    Return:
      (internal_stats, debug)
    where internal_stats contains:
      - typical (prob-weighted expected internal)
      - best    (minimum branch)
      - worst   (maximum branch)
    """
    pins = cell.get("pins") or {}
    rng = random.Random(seed)

    # related_pin -> list of (when_expr, contrib)
    per_related: Dict[str, List[Tuple[Optional[str], float]]] = {}

    debug: Dict[str, Any] = {
        "output_pins_only": output_pins_only,
        "toggle_prob": toggle_prob,
        "index_frac": frac,
        "used_entries": 0,
        "skipped_entries": 0,
        "used_related_pins": 0,
        "per_related_pin": {},
        "considered_output_pins": [],
    }

    for pin_name, pin in pins.items():
        pin = pin or {}
        direction = str(pin.get("direction") or "").strip().lower()

        if output_pins_only and direction != "output":
            continue

        debug["considered_output_pins"].append(pin_name)

        ip_list = pin.get("internal_power") or []
        if not isinstance(ip_list, list):
            continue

        for ip in ip_list:
            related_pin = (ip or {}).get("related_pin")
            related_pin = str(related_pin).strip() if related_pin is not None else ""
            if not related_pin:
                related_pin = f"__unknown_related__@{pin_name}"

            contrib = entry_internal_contrib(ip, frac=frac, toggle_prob=toggle_prob)
            if contrib is None:
                debug["skipped_entries"] += 1
                continue

            when_expr = (ip or {}).get("when")
            when_expr = str(when_expr) if when_expr is not None else None

            per_related.setdefault(related_pin, []).append((when_expr, float(contrib)))
            debug["used_entries"] += 1

    total_typical = 0.0
    total_best = 0.0
    total_worst = 0.0

    for rp, entries in per_related.items():
        if not entries:
            continue

        # split conditional vs default
        conds: List[Tuple[str, float]] = []
        defaults: List[float] = []
        for w, c in entries:
            w2 = _strip_quotes(w or "").strip()
            if not w2:
                defaults.append(c)
            else:
                conds.append((w2, c))

        # compute best/worst across all available branches (including defaults)
        all_vals = [c for _, c in conds] + defaults
        rp_best = min(all_vals) if all_vals else 0.0
        rp_worst = max(all_vals) if all_vals else 0.0

        default_base = (sum(defaults) / len(defaults)) if defaults else None

        # probability-weighted typical
        probs: List[Tuple[float, float, int, str]] = []  # (p, contrib, n_vars, method)
        sum_p = 0.0
        max_vars = 0
        methods = {}

        for wexpr, c in conds:
            p, nv, method = when_probability(
                wexpr, max_enum_vars=max_enum_vars, mc_samples=mc_samples, rng=rng
            )
            probs.append((p, c, nv, method))
            sum_p += p
            max_vars = max(max_vars, nv)
            methods[method] = methods.get(method, 0) + 1

        eps = 1e-9
        normalized = False

        if not probs:
            # only default branches
            rp_typical = float(default_base or 0.0)
        else:
            if default_base is not None and sum_p < 1.0 + eps:
                # assume (approximately) mutually-exclusive and not fully covering => remainder goes to default
                remainder = max(0.0, 1.0 - sum_p)
                rp_typical = sum(p * c for (p, c, _, _) in probs) + remainder * float(default_base)
            else:
                # either no default or sum_p > 1 (overlap or non-exhaustive)
                # normalize by sum_p to avoid over/under-counting
                if sum_p <= eps:
                    # degenerate: fallback to average
                    rp_typical = sum(c for (_, c, _, _) in probs) / len(probs)
                else:
                    normalized = True
                    rp_typical = sum(p * c for (p, c, _, _) in probs) / sum_p

        total_typical += rp_typical
        total_best += rp_best
        total_worst += rp_worst

        debug["used_related_pins"] += 1
        debug["per_related_pin"][rp] = {
            "n_entries": len(entries),
            "n_conditional": len(conds),
            "n_default": len(defaults),
            "sum_when_prob": sum_p,
            "normalized": normalized,
            "max_when_vars": max_vars,
            "when_methods": methods,
            "typical": rp_typical,
            "best": rp_best,
            "worst": rp_worst,
            "default_base": default_base,
        }

    stats = {
        "typical": total_typical,
        "best": total_best,
        "worst": total_worst,
    }
    return stats, debug


# -----------------------------
# Pipeline
# -----------------------------

def compute_all(
    out_dir: Path,
    frac: float,
    toggle_prob: float,
    output_pins_only: bool,
    max_enum_vars: int,
    mc_samples: int,
    seed: int,
) -> List[Dict[str, Any]]:
    cells_dir = out_dir / "cells"
    if not cells_dir.exists():
        raise FileNotFoundError(f"Missing directory: {cells_dir} (did you run the cache/export step?)")

    results: List[Dict[str, Any]] = []

    for cell_path in sorted(cells_dir.glob("*.json")):
        cell = read_json(cell_path)
        name = cell.get("name") or cell_path.stem

        leak_v, leak_src = estimate_leakage_power(cell)

        internal_stats, internal_dbg = estimate_internal_power(
            cell,
            frac=frac,
            toggle_prob=toggle_prob,
            output_pins_only=output_pins_only,
            max_enum_vars=max_enum_vars,
            mc_samples=mc_samples,
            seed=seed,
        )

        internal_typ = internal_stats["typical"]
        internal_best = internal_stats["best"]
        internal_worst = internal_stats["worst"]

        rec = {
            "cell": name,
            "area": to_float(cell.get("area")),
            "leakage_power": leak_v,
            "leakage_source": leak_src,

            # keep compatibility: internal_power_est == typical
            "internal_power_est": internal_typ,
            "internal_power_typical": internal_typ,
            "internal_power_best": internal_best,
            "internal_power_worst": internal_worst,

            "toggle_prob": toggle_prob,
            "index_frac": frac,
            "internal_output_only": output_pins_only,
            "when_max_enum_vars": max_enum_vars,
            "when_mc_samples": mc_samples,
            "seed": seed,

            "total_power_est": internal_typ + (leak_v or 0.0),
            "total_power_best": internal_best + (leak_v or 0.0),
            "total_power_worst": internal_worst + (leak_v or 0.0),

            "internal_debug": internal_dbg,
            "source_file": str(cell_path),
        }
        results.append(rec)

    # sort by typical total desc
    results.sort(key=lambda r: (r["total_power_est"] if r["total_power_est"] is not None else -1.0), reverse=True)
    return results


def write_outputs(out_dir: Path, results: List[Dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    write_json(out_dir / "power_estimates.json", results)

    csv_path = out_dir / "power_estimates.csv"
    fields = [
        "cell", "area",
        "leakage_power", "leakage_source",
        "internal_power_typical", "internal_power_best", "internal_power_worst",
        "total_power_est", "total_power_best", "total_power_worst",
        "toggle_prob", "index_frac",
        "internal_output_only",
        "when_max_enum_vars", "when_mc_samples",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k) for k in fields})


def main() -> int:
    ap = argparse.ArgumentParser(description="Estimate per-gate internal/leakage power from out/cells/*.json")
    ap.add_argument("--out-dir", default="out", help="Project output directory containing cells/ (default: out)")
    ap.add_argument("--index-frac", type=float, default=1.0 / 3.0,
                    help="Index pick fraction for both index_1 and index_2 in [0,1] (default: 0.3333)")
    ap.add_argument("--toggle-prob", type=float, default=0.5,
                    help="Assumed toggle probability for related input (default: 0.5). rise/fall each use toggle_prob/2.")
    ap.add_argument("--include-non-output-pins", action="store_true",
                    help="If set, also consider internal_power attached to non-output pins (not recommended).")
    ap.add_argument("--max-enum-vars", type=int, default=12,
                    help="Max vars in 'when' to do exact enumeration (default: 12). Larger uses Monte Carlo.")
    ap.add_argument("--mc-samples", type=int, default=20000,
                    help="Monte Carlo samples for 'when' probability when too many vars (default: 20000).")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for Monte Carlo (default: 0).")
    ap.add_argument("--top", type=int, default=10, help="Show top N cells (default: 10)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    output_only = not args.include_non_output_pins

    results = compute_all(
        out_dir,
        frac=args.index_frac,
        toggle_prob=args.toggle_prob,
        output_pins_only=output_only,
        max_enum_vars=args.max_enum_vars,
        mc_samples=args.mc_samples,
        seed=args.seed,
    )
    write_outputs(out_dir, results)

    print(f"[Done] Wrote: {out_dir / 'power_estimates.json'}")
    print(f"[Done] Wrote: {out_dir / 'power_estimates.csv'}\n")

    print(f"Top {min(args.top, len(results))} cells by total_power_est (typical):")
    for r in results[: args.top]:
        leak = (r["leakage_power"] or 0.0)
        print(
            f"  {r['cell']:<20s} total={r['total_power_est']:.6g}  "
            f"internal={r['internal_power_typical']:.6g}  leak={leak:.6g}  "
            f"[best={r['internal_power_best']:.6g}, worst={r['internal_power_worst']:.6g}] "
            f"(idx_frac={r['index_frac']:.2f}, toggle={r['toggle_prob']:.2f})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
