"""Template mining with Drain3. Person 1, Phase 4.

``assign_templates(events, dataset)`` adds ``template_id`` and ``template`` to the events frame and
returns the templates table (``TEMPLATE_COLUMNS``).

* Variable parts (UUIDs, ``req-…`` ids, IPs, hex, file paths, numbers) are masked to ``<*>`` first.
* For speed, Drain3 sees each **distinct masked message once** (BGL: 4.7M lines, far fewer distinct
  masked messages). The result is the same as streaming every line, because identical inputs always land
  in the same cluster.
* Drain generalises any differing token, so ``VM Started`` / ``VM Stopped`` or ``spawn`` / ``destroy``
  would share a template. Because real variables are already masked, a Drain ``<*>`` over plain words
  with few distinct values (≤ ``MAX_SPLIT_VALUES``) is a *category*, not a variable: we split on it.
  Grouping accuracy vs. Loghub's labelled ``*_2k.log_structured.csv``: BGL 0.97 → **0.991**
  (115 templates vs. 120), OpenStack 0.85 → **1.000** (43 vs. 43). Full data: BGL 525 templates in ~12 s,
  OpenStack 64 templates (every VM lifecycle step is its own template).
* Template ids are **stable**: numbered by first appearance in time order → ``bgl_T1``, ``bgl_T2``, …
  The same input file always gives the same ids.

Usage::

    python -m logpulse.data.templates bgl data/raw/bgl/BGL_2k.log
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

from logpulse.contracts import EVENT_COLUMNS, TEMPLATE_COLUMNS

PARAM = "<*>"
SIM_THRESHOLD = 0.5
DEPTH = 4

MAX_SPLIT_VALUES = 8
_WORD_RE = re.compile(r"""^["'(\[]?[A-Za-z][A-Za-z_\-]*["')\].,:;!]?$""")   # a plain word, maybe quoted
_PARAM_RUN_RE = re.compile(r"<\*>(?:[,;]?<\*>)+")          # "<*>,<*>" (IP lists) -> "<*>"

# Order matters: paths (incl. query string) first, then ids, then numbers.
MASK_PATTERNS: list[str] = [
    r"(?<![\w:<>])(?:/[\w.\-]+)+/?(?:\?[^\s\"]*)?",                       # file / URL path (+ query)
    r"\breq-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",   # OpenStack request id
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",        # UUID
    r"\b[0-9a-f]{32}\b",                                                        # OpenStack user/tenant id
    r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b",                                    # IPv4[:port]
    r"\b0x[0-9a-fA-F]+\b",                                                      # hex
    r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b",  # date words
    r"(?<![A-Za-z0-9<>])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9<>])",                   # number
    r"(?<![\w.<>])(?=[0-9a-fA-F]*\d)[0-9a-fA-F]{6,}(?![\w.<>])",                   # bare hex word (register dumps)
]
_COMPILED = [re.compile(p) for p in MASK_PATTERNS]


def mask_message(message: str) -> str:
    """Replace variable parts with ``<*>`` (same masking Drain3 applies)."""
    for rx in _COMPILED:
        message = rx.sub(PARAM, message)
    return _PARAM_RUN_RE.sub(PARAM, message)


def build_template_miner(dataset: str) -> TemplateMiner:
    """A Drain3 miner with our masking config (in-memory, no persistence)."""
    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = SIM_THRESHOLD
    cfg.drain_depth = DEPTH
    cfg.drain_max_children = 100
    cfg.parametrize_numeric_tokens = True
    cfg.mask_prefix = "<"
    cfg.mask_suffix = ">"
    cfg.masking_instructions = [MaskingInstruction(p, "*") for p in MASK_PATTERNS]
    cfg.profiling_enabled = False
    return TemplateMiner(persistence_handler=None, config=cfg)


def assign_templates(df: pd.DataFrame, dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add ``template_id`` / ``template`` to events (expects time-sorted rows) and build the templates table."""
    messages = df["message"].astype("object").fillna("").to_numpy()
    raw_codes, raw_uniques = pd.factorize(messages, sort=False)              # distinct raw messages
    masked = [mask_message(m) for m in raw_uniques]
    masked_codes, masked_uniques = pd.factorize(np.asarray(masked, dtype=object), sort=False)

    miner = build_template_miner(dataset)
    cluster_of_masked = [miner.add_log_message(m)["cluster_id"] for m in masked_uniques]
    drain_templates = {c.cluster_id: c.get_template() for c in miner.drain.clusters}
    final_of_masked = refine_templates(list(masked_uniques), cluster_of_masked, drain_templates)

    tmpl_codes, tmpl_uniques = pd.factorize(np.asarray(final_of_masked, dtype=object), sort=False)
    event_tmpl = tmpl_codes[masked_codes][raw_codes]
    # stable ids: templates numbered by first appearance in the (time-sorted) events
    order = pd.unique(event_tmpl)
    rank = np.empty(len(tmpl_uniques), dtype=np.int64)
    rank[order] = np.arange(len(order))
    ids = [f"{dataset}_T{i}" for i in range(1, len(order) + 1)]
    texts = [str(tmpl_uniques[c]) for c in order]

    out = df.copy()
    out["template_id"] = pd.Categorical.from_codes(rank[event_tmpl], categories=ids)
    out["template"] = pd.Categorical.from_codes(rank[event_tmpl], categories=pd.Index(texts, dtype=object))
    out = out[EVENT_COLUMNS]
    out.attrs = dict(df.attrs)

    return out, build_templates_table(out, dataset)


def refine_templates(masked: list[str], clusters: list[int], drain_templates: dict[int, str]) -> list[str]:
    """Final template per masked message: Drain's template with low-cardinality word slots filled in."""
    tokens = [m.split() for m in masked]
    tmpl_tokens = {cid: t.split() for cid, t in drain_templates.items()}
    values: dict[tuple[int, int], set[str]] = {}
    mixed: set[tuple[int, int]] = set()
    for toks, cid in zip(tokens, clusters):
        tt = tmpl_tokens[cid]
        if len(tt) != len(toks):
            continue
        for i, (t, v) in enumerate(zip(tt, toks)):
            if t == PARAM:
                if _WORD_RE.match(v):
                    values.setdefault((cid, i), set()).add(v)
                else:
                    mixed.add((cid, i))
    split = {k for k, v in values.items() if k not in mixed and 1 < len(v) <= MAX_SPLIT_VALUES}

    out = []
    for toks, cid in zip(tokens, clusters):
        tt = tmpl_tokens[cid]
        if len(tt) == len(toks) and any((cid, i) in split for i in range(len(tt))):
            out.append(" ".join(toks[i] if (cid, i) in split else t for i, t in enumerate(tt)))
        else:
            out.append(drain_templates[cid])
    return out


def build_templates_table(events: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """One row per template: count, first/last seen, most common level (``TEMPLATE_COLUMNS``)."""
    if events.empty:
        return pd.DataFrame(columns=TEMPLATE_COLUMNS)
    g = events.groupby("template_id", observed=True, sort=False)
    table = g.agg(template=("template", "first"), count=("event_id", "size"),
                  first_seen=("timestamp", "min"), last_seen=("timestamp", "max"))
    levels = pd.crosstab(events["template_id"], events["level"].astype(str))
    table["dominant_level"] = levels.idxmax(axis=1).reindex(table.index)
    table = table.reset_index()
    table["dataset"] = dataset
    table["template"] = table["template"].astype(str)
    table["template_id"] = table["template_id"].astype(str)
    table["count"] = table["count"].astype("int64")
    table["_n"] = table["template_id"].str.rsplit("_T", n=1).str[1].astype(int)
    return table.sort_values("_n").drop(columns="_n").reset_index(drop=True)[TEMPLATE_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine templates for one log file and print the top ones.")
    parser.add_argument("dataset", choices=["bgl", "openstack"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args()
    if args.dataset == "bgl":
        from logpulse.data.bgl_parser import parse_bgl_file
        df = parse_bgl_file(args.path)
    else:
        from logpulse.data.openstack_parser import default_openstack_paths, parse_openstack_files
        paths = default_openstack_paths(args.path) if args.path.is_dir() else [args.path]
        df = parse_openstack_files(paths)
    events, table = assign_templates(df, args.dataset)
    print(f"events {len(events)}  templates {len(table)}")
    with pd.option_context("display.max_colwidth", 110, "display.width", 200):
        print(table.sort_values("count", ascending=False).head(args.top)[["template_id", "count", "dominant_level", "template"]]
              .to_string(index=False))


if __name__ == "__main__":
    main()
