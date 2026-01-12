#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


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


def norm_p1_list(s: str) -> List[float]:
    items = [x.strip() for x in (s or "").split(",") if x.strip()]
    out: List[float] = []
    seen = set()
    for it in items:
        try:
            v = float(it)
        except Exception:
            raise ValueError(f"Bad p1 value: {it}")
        v = 0.0 if v < 0 else 1.0 if v > 1 else v
        key = round(v, 12)
        if key in seen:
            continue
        seen.add(key)
        out.append(v)
    if not out:
        raise ValueError("Empty --p1-list")
    return out


def p1_col_suffix(p: float) -> str:
    s = f"{p:.2f}"
    return s.replace(".", "p").replace("-", "m")


def _strip_quotes(s: str) -> str:
    s = (s or "").strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1].strip()
    return s


# -----------------------------
# Table lookup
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
# when parser
# -----------------------------

@dataclass(frozen=True)
class Tok:
    kind: str
    val: str


def tokenize_when(expr: str) -> List[Tok]:
    s = _strip_quotes(expr)
    out: List[Tok] = []
    i = 0
    n = len(s)

    def is_id_start(ch: str) -> bool:
        return ch.isalpha() or ch == "_" or ch == "\\"

    def is_id(ch: str) -> bool:
        return ch.isalnum() or ch in "._:$[]/\\"  # permissive

    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue

        if ch == "(":
            out.append(Tok("LP", ch)); i += 1; continue
        if ch == ")":
            out.append(Tok("RP", ch)); i += 1; continue

        if ch in "!~&|^'":
            if ch == "&" and i + 1 < n and s[i + 1] == "&":
                out.append(Tok("OP", "&")); i += 2; continue
            if ch == "|" and i + 1 < n and s[i + 1] == "|":
                out.append(Tok("OP", "|")); i += 2; continue
            out.append(Tok("OP", ch)); i += 1; continue

        if ch.isdigit():
            j = i
            while j < n and s[j].isdigit():
                j += 1
            out.append(Tok("NUM", s[i:j]))
            i = j
            continue

        if is_id_start(ch):
            j = i + 1
            while j < n and is_id(s[j]):
                j += 1
            out.append(Tok("ID", s[i:j]))
            i = j
            continue

        i += 1

    out.append(Tok("END", ""))
    return out


@dataclass
class Node:
    kind: str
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
        return self.parse_or()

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


# -----------------------------
# Multi-p1 probability cache
# -----------------------------

@dataclass
class WhenCacheEntry:
    n_vars: int
    method: str  # "const","default","enum","mc"
    sat_count_by_ones: Optional[List[int]] = None
    ast: Optional[Node] = None
    vars_list: Optional[List[str]] = None


class WhenProbCache:
    def __init__(self, max_enum_vars: int, mc_samples: int, seed: int):
        self.max_enum_vars = max_enum_vars
        self.mc_samples = mc_samples
        self.seed = seed
        self._cache: Dict[str, WhenCacheEntry] = {}

    def _build(self, expr: str) -> WhenCacheEntry:
        expr2 = _strip_quotes(expr).strip()
        if not expr2:
            return WhenCacheEntry(n_vars=0, method="default")

        toks = tokenize_when(expr2)
        ast = WhenParser(toks).parse()

        vars_set: Set[str] = set()
        collect_vars(ast, vars_set)
        vars_list = sorted(vars_set)
        n = len(vars_list)

        if n == 0:
            v = eval_node(ast, {})
            hist = [1] if v == 1 else [0]
            return WhenCacheEntry(n_vars=0, method="const", sat_count_by_ones=hist)

        if n <= self.max_enum_vars:
            sat_by_ones = [0] * (n + 1)
            env: Dict[str, int] = {}
            for mask in range(1 << n):
                ones = 0
                for i, vname in enumerate(vars_list):
                    bit = (mask >> i) & 1
                    env[vname] = bit
                    ones += bit
                if eval_node(ast, env) == 1:
                    sat_by_ones[ones] += 1
            return WhenCacheEntry(n_vars=n, method="enum", sat_count_by_ones=sat_by_ones)

        return WhenCacheEntry(n_vars=n, method="mc", ast=ast, vars_list=vars_list)

    def probabilities(self, expr: str, p1_list: List[float]) -> Tuple[List[float], int, str]:
        expr2 = _strip_quotes(expr).strip()
        if expr2 not in self._cache:
            self._cache[expr2] = self._build(expr2)
        e = self._cache[expr2]

        if e.method == "default":
            return ([1.0 for _ in p1_list], 0, "default")

        if e.method == "const":
            v = 1.0 if (e.sat_count_by_ones and e.sat_count_by_ones[0] == 1) else 0.0
            return ([v for _ in p1_list], 0, "const")

        if e.method == "enum":
            n = e.n_vars
            hist = e.sat_count_by_ones or [0] * (n + 1)
            probs: List[float] = []
            for p1 in p1_list:
                p1 = 0.0 if p1 < 0 else 1.0 if p1 > 1 else p1
                p0 = 1.0 - p1
                s = 0.0
                for k, cnt in enumerate(hist):
                    if cnt:
                        s += cnt * (p1 ** k) * (p0 ** (n - k))
                probs.append(s)
            return (probs, n, "enum")

        # MC per p1
        assert e.ast is not None and e.vars_list is not None
        ast = e.ast
        vars_list = e.vars_list
        n = e.n_vars

        probs = []
        for p1 in p1_list:
            rng = random.Random(self.seed)
            hit = 0
            env: Dict[str, int] = {}
            for _ in range(self.mc_samples):
                for v in vars_list:
                    env[v] = 1 if rng.random() < p1 else 0
                hit += eval_node(ast, env)
            probs.append(hit / self.mc_samples)
        return (probs, n, "mc")


# -----------------------------
# Internal power
# -----------------------------

def entry_internal_contrib(ip_entry: Dict[str, Any], frac: float, toggle_prob: float) -> Optional[float]:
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
        return float(fall_v) * float(toggle_prob)
    if fall_v is None:
        return float(rise_v) * float(toggle_prob)
    return float(rise_v) * pr + float(fall_v) * pf


def estimate_internal_mean_var_multi_p1(
    cell: Dict[str, Any],
    frac: float,
    toggle_prob: float,
    p1_list: List[float],
    when_cache: WhenProbCache,
    output_pins_only: bool = True,
) -> Tuple[Dict[float, Dict[str, float]], Dict[str, Any]]:
    pins = cell.get("pins") or {}
    per_related: Dict[str, List[Tuple[Optional[str], float]]] = {}

    debug: Dict[str, Any] = {
        "output_pins_only": output_pins_only,
        "toggle_prob": toggle_prob,
        "index_frac": frac,
        "p1_list": p1_list,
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

    cell_mean = {p: 0.0 for p in p1_list}
    cell_var = {p: 0.0 for p in p1_list}

    for rp, entries in per_related.items():
        if not entries:
            continue

        conds: List[Tuple[str, float]] = []
        defaults: List[float] = []
        for w, c in entries:
            w2 = _strip_quotes(w or "").strip()
            if not w2:
                defaults.append(c)
            else:
                conds.append((w2, c))

        default_base = (sum(defaults) / len(defaults)) if defaults else None

        if not conds:
            x = float(default_base or 0.0)
            for p in p1_list:
                cell_mean[p] += x
            debug["used_related_pins"] += 1
            continue

        when_probs: List[List[float]] = []
        for wexpr, _c in conds:
            probs, _nv, _method = when_cache.probabilities(wexpr, p1_list)
            when_probs.append(probs)

        eps = 1e-12
        for j, p in enumerate(p1_list):
            pis = [when_probs[i][j] for i in range(len(conds))]
            sum_p = sum(pis)

            E = 0.0
            E2 = 0.0

            if default_base is not None and sum_p < 1.0 + 1e-9:
                rem = max(0.0, 1.0 - sum_p)
                for (pi, (_w, c)) in zip(pis, conds):
                    E += pi * c
                    E2 += pi * (c * c)
                E += rem * float(default_base)
                E2 += rem * float(default_base) * float(default_base)
            else:
                if sum_p <= eps:
                    vals = [c for (_w, c) in conds]
                    x = sum(vals) / len(vals)
                    E = x
                    E2 = x * x
                else:
                    inv = 1.0 / sum_p
                    for (pi, (_w, c)) in zip(pis, conds):
                        pp = pi * inv
                        E += pp * c
                        E2 += pp * (c * c)

            var = E2 - E * E
            if var < 0 and var > -1e-12:
                var = 0.0

            cell_mean[p] += E
            cell_var[p] += var

        debug["used_related_pins"] += 1

    stats_by_p1: Dict[float, Dict[str, float]] = {}
    for p in p1_list:
        v = cell_var[p]
        stats_by_p1[p] = {
            "mean": cell_mean[p],
            "var": v,
            "std": math.sqrt(v) if v > 0 else 0.0,
        }

    return stats_by_p1, debug


# -----------------------------
# Pipeline
# -----------------------------

def compute_all(
    out_dir: Path,
    frac: float,
    toggle_prob: float,
    p1_list: List[float],
    output_pins_only: bool,
    max_enum_vars: int,
    mc_samples: int,
    seed: int,
    write_debug: bool,
) -> List[Dict[str, Any]]:
    cells_dir = out_dir / "cells"
    if not cells_dir.exists():
        raise FileNotFoundError(f"Missing directory: {cells_dir}")

    when_cache = WhenProbCache(max_enum_vars=max_enum_vars, mc_samples=mc_samples, seed=seed)

    results: List[Dict[str, Any]] = []
    for cell_path in sorted(cells_dir.glob("*.json")):
        cell = read_json(cell_path)
        name = cell.get("name") or cell_path.stem

        stats_by_p1, dbg = estimate_internal_mean_var_multi_p1(
            cell,
            frac=frac,
            toggle_prob=toggle_prob,
            p1_list=p1_list,
            when_cache=when_cache,
            output_pins_only=output_pins_only,
        )

        rec: Dict[str, Any] = {
            "cell": name,
            "area": to_float(cell.get("area")),
            "toggle_prob": toggle_prob,
            "index_frac": frac,
            "internal_output_only": output_pins_only,
            "when_max_enum_vars": max_enum_vars,
            "when_mc_samples": mc_samples,
            "seed": seed,
        }

        for p in p1_list:
            suf = p1_col_suffix(p)
            mean = stats_by_p1[p]["mean"]
            std = stats_by_p1[p]["std"]
            rec[f"1sigmatotal_p1_{suf}"] = mean + std

        if write_debug:
            rec["internal_debug"] = dbg
            rec["source_file"] = str(cell_path)

        results.append(rec)

    mid = p1_list[len(p1_list) // 2]
    mid_suf = p1_col_suffix(mid)
    sort_key = f"1sigmatotal_p1_{mid_suf}"
    results.sort(key=lambda r: float(r.get(sort_key, 0.0)), reverse=True)
    return results


def write_outputs(out_dir: Path, results: List[Dict[str, Any]], p1_list: List[float], write_debug: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    json_name = "internal_multi.json" if write_debug else "internal_multi_nodbg.json"
    write_json(out_dir / json_name, results)

    csv_path = out_dir / "internal_multi.csv"
    base_fields = [
        "cell", "area",
        "toggle_prob", "index_frac",
        "internal_output_only",
        "when_max_enum_vars", "when_mc_samples",
    ]

    per_p1_fields: List[str] = []
    for p in p1_list:
        suf = p1_col_suffix(p)
        per_p1_fields.append(f"1sigmatotal_p1_{suf}")

    fields = base_fields + per_p1_fields

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k) for k in fields})


def main() -> int:
    ap = argparse.ArgumentParser(description="Internal power 1-sigma total (mean+std) for multiple p1 values")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--index-frac", type=float, default=1.0 / 3.0)
    ap.add_argument("--toggle-prob", type=float, default=0.5)
    ap.add_argument("--p1-list", required=True, help="e.g. 0,0.1,0.5,0.9,1")
    ap.add_argument("--include-non-output-pins", action="store_true")
    ap.add_argument("--max-enum-vars", type=int, default=12)
    ap.add_argument("--mc-samples", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-debug", action="store_true")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    p1_list = norm_p1_list(args.p1_list)
    out_dir = Path(args.out_dir).resolve()
    output_only = not args.include_non_output_pins
    write_debug = not args.no_debug

    results = compute_all(
        out_dir,
        frac=args.index_frac,
        toggle_prob=args.toggle_prob,
        p1_list=p1_list,
        output_pins_only=output_only,
        max_enum_vars=args.max_enum_vars,
        mc_samples=args.mc_samples,
        seed=args.seed,
        write_debug=write_debug,
    )
    write_outputs(out_dir, results, p1_list=p1_list, write_debug=write_debug)

    print(f"[Done] Wrote CSV:  {out_dir / 'internal_multi.csv'}")
    print(f"[Done] Wrote JSON: {out_dir / ('internal_multi.json' if write_debug else 'internal_multi_nodbg.json')}\n")

    mid = p1_list[len(p1_list) // 2]
    mid_suf = p1_col_suffix(mid)
    k_1sig = f"1sigmatotal_p1_{mid_suf}"

    print(f"Top {min(args.top, len(results))} cells by 1sigmatotal at p1={mid:.2f}:")
    for r in results[: args.top]:
        print(f"  {r['cell']:<20s} 1sigmatotal={float(r[k_1sig]):.6g}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
