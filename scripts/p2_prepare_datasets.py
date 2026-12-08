"""Build real BGL and OpenStack processed Parquet files from raw archives for Sentinel testing/tuning."""
from __future__ import annotations

import argparse
import json
import re
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from logpulse.config import INCIDENT_GAP, TRAIN_FRACTION, WINDOW_BY_DATASET, processed_path
from logpulse.contracts import EVENT_COLUMNS, INCIDENT_COLUMNS, METRIC_COLUMNS, TEMPLATE_COLUMNS

LEVEL_MAP = {
    "INFO": "INFO",
    "WARNING": "WARNING",
    "WARN": "WARNING",
    "ERROR": "ERROR",
    "SEVERE": "ERROR",
    "FATAL": "FATAL",
    "FAILURE": "FATAL",
    "CRITICAL": "FATAL",
}

OS_LINE_RE = re.compile(
    r"^(\S+)\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+)\s+\d+\s+(\w+)\s+(\S+)\s+\[(.*?)\]\s*(.*)$"
)
REQ_RE = re.compile(r"(req-[0-9a-f-]+)")
INSTANCE_RE = re.compile(r"\[instance:\s*([0-9a-f-]{36})\]")
LATENCY_RE = re.compile(r"time:\s*([0-9.]+)")
STATUS_RE = re.compile(r"status:\s*(\d{3})")
DURATION_RE = re.compile(r"Took\s+([0-9.]+)\s+seconds")

_MASK_PATTERNS = [
    (re.compile(r"req-[0-9a-f-]+"), "<*>"),
    (re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"), "<*>"),
    (re.compile(r"R\d+-M\d+-N\d+-[CI]:J\d+-U\d+"), "<*>"),
    (re.compile(r"0x[0-9a-fA-F]+"), "<*>"),
    (re.compile(r"\b[0-9a-fA-F]{8,}\b"), "<*>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<*>"),
    (re.compile(r"(?:^|(?<=core\.)|(?<=[\s=:,/\[(]))-?\d+(?:\.\d+)?\b"), "<*>"),
    (re.compile(r"/[^\s\"']+"), "<*>"),
]

EVENT_ARROW_SCHEMA = pa.schema(
    [
        ("event_id", pa.string()),
        ("dataset", pa.string()),
        ("line_no", pa.int64()),
        ("timestamp", pa.timestamp("ns", tz="UTC")),
        ("component", pa.string()),
        ("location", pa.string()),
        ("source", pa.string()),
        ("level", pa.string()),
        ("raw_level", pa.string()),
        ("template_id", pa.string()),
        ("template", pa.string()),
        ("message", pa.string()),
        ("request_id", pa.string()),
        ("instance_id", pa.string()),
        ("latency_s", pa.float64()),
        ("status_code", pa.float64()),
        ("duration_s", pa.float64()),
        ("is_alert", pa.bool_()),
        ("alert_type", pa.string()),
    ]
)


def _mask_message(msg: str) -> str:
    s = msg
    for pat, repl in _MASK_PATTERNS:
        s = pat.sub(repl, s)
    return s


def _rack_from_location(loc: str) -> str:
    if loc and loc.startswith("R") and "-" in loc:
        prefix = loc.split("-", 1)[0]
        if len(prefix) >= 2 and prefix[1:].isdigit():
            return prefix
    return "UNKNOWN"


def _active_window_index(unique_windows: pd.Series, freq: str, max_gap_min: int = 60) -> pd.DatetimeIndex:
    """Build dense window index within active logging sessions (do not fill multi-hour downtime gaps)."""
    sorted_ws = np.sort(pd.to_datetime(unique_windows, utc=True).unique())
    if len(sorted_ws) == 0:
        return pd.DatetimeIndex([], tz="UTC")
    step = pd.Timedelta(freq)
    max_gap = pd.Timedelta(minutes=max_gap_min)
    windows: list[pd.Timestamp] = []
    for i, w in enumerate(sorted_ws):
        w_ts = pd.Timestamp(w).tz_convert("UTC") if pd.Timestamp(w).tzinfo else pd.Timestamp(w, tz="UTC")
        if i > 0:
            prev_ts = windows[-1]
            diff = w_ts - prev_ts
            if step < diff <= max_gap:
                fill = pd.date_range(prev_ts + step, w_ts, freq=freq, inclusive="left", tz="UTC")
                windows.extend(fill)
        windows.append(w_ts)
    return pd.DatetimeIndex(windows, tz="UTC")


def _assign_templates(df: pd.DataFrame, dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    msgs = df["message"].fillna("").astype(str)
    unique_msgs = msgs.unique()
    msg_to_tpl = {m: _mask_message(m) for m in unique_msgs}

    tpl_to_id: dict[str, str] = {}
    msg_to_tid: dict[str, str] = {}
    for m in unique_msgs:
        tmpl = msg_to_tpl[m]
        tid = tpl_to_id.get(tmpl)
        if tid is None:
            tid = f"{dataset}_T{len(tpl_to_id) + 1}"
            tpl_to_id[tmpl] = tid
        msg_to_tid[m] = tid

    df = df.copy()
    df["template_id"] = msgs.map(msg_to_tid)
    df["template"] = msgs.map(msg_to_tpl)

    lvl_mode = (
        df.groupby(["template_id", "level"], sort=False)
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=False)
        .drop_duplicates("template_id")
        .set_index("template_id")["level"]
    )
    agg = df.groupby("template_id", sort=False).agg(
        template=("template", "first"),
        count=("event_id", "count"),
        first_seen=("timestamp", "min"),
        last_seen=("timestamp", "max"),
    )
    agg["dataset"] = dataset
    agg["dominant_level"] = agg.index.map(lvl_mode)
    templates_df = agg.reset_index()[TEMPLATE_COLUMNS]
    return df, templates_df


def _build_metrics(events: pd.DataFrame, templates: pd.DataFrame, dataset: str) -> pd.DataFrame:
    freq = WINDOW_BY_DATASET[dataset]
    ev = events
    ws_series = ev["timestamp"].dt.floor(freq)

    lvl = ev["level"]
    tmp = pd.DataFrame(
        {
            "window_start": ws_series,
            "component": ev["component"],
            "event_id": ev["event_id"],
            "template_id": ev["template_id"],
            "_info": (lvl == "INFO").astype("int64"),
            "_warn": (lvl == "WARNING").astype("int64"),
            "_err": (lvl == "ERROR").astype("int64"),
            "_fatal": (lvl == "FATAL").astype("int64"),
            "_alert": ev["is_alert"].astype("int64"),
        }
    )

    if dataset == "bgl":
        msgs = ev["message"].fillna("").astype(str)
        tmp["_ce"] = (msgs.str.contains("corrected", case=False, regex=False) | msgs.str.startswith("CE sym")).astype("int64")
        tmp["_h4"] = 0
        tmp["_h5"] = 0
    else:
        tmp["_ce"] = 0
        sc = ev["status_code"]
        tmp["_h4"] = ((sc >= 400) & (sc < 500)).astype("int64")
        tmp["_h5"] = ((sc >= 500) & (sc < 600)).astype("int64")

    agg = tmp.groupby(["window_start", "component"], sort=False).agg(
        event_count=("event_id", "count"),
        info_count=("_info", "sum"),
        warning_count=("_warn", "sum"),
        error_count=("_err", "sum"),
        fatal_count=("_fatal", "sum"),
        unique_templates=("template_id", "nunique"),
        corrected_error_count=("_ce", "sum"),
        http_4xx_count=("_h4", "sum"),
        http_5xx_count=("_h5", "sum"),
        alert_count=("_alert", "sum"),
    )

    if dataset == "openstack":
        lat_df = ev.loc[ev["latency_s"].notna(), ["latency_s"]].copy()
        lat_df["window_start"] = ws_series.loc[lat_df.index]
        lat_df["component"] = ev.loc[lat_df.index, "component"]
        dur_df = ev.loc[ev["duration_s"].notna(), ["duration_s"]].copy()
        dur_df["window_start"] = ws_series.loc[dur_df.index]
        dur_df["component"] = ev.loc[dur_df.index, "component"]
        agg["latency_p95_s"] = lat_df.groupby(["window_start", "component"])["latency_s"].quantile(0.95)
        agg["duration_p95_s"] = dur_df.groupby(["window_start", "component"])["duration_s"].quantile(0.95)
    else:
        agg["latency_p95_s"] = np.nan
        agg["duration_p95_s"] = np.nan

    tpl_first = templates.set_index("template_id")["first_seen"]
    ev_tpl_first = tmp["template_id"].map(tpl_first).dt.floor(freq)
    new_ev = tmp.loc[tmp["window_start"] == ev_tpl_first]
    agg["new_template_count"] = new_ev.groupby(["window_start", "component"])["template_id"].nunique()
    agg["new_template_count"] = agg["new_template_count"].fillna(0).astype("int64")

    active_ws = _active_window_index(ws_series, freq, max_gap_min=60)
    comps = sorted(ev["component"].unique().tolist())
    if len(active_ws) * len(comps) <= 1_500_000:
        full_idx = pd.MultiIndex.from_product([active_ws, comps], names=["window_start", "component"])
        agg = agg.reindex(full_idx)
        zero_cols = [
            "event_count", "info_count", "warning_count", "error_count", "fatal_count",
            "unique_templates", "new_template_count", "corrected_error_count",
            "http_4xx_count", "http_5xx_count", "alert_count",
        ]
        agg[zero_cols] = agg[zero_cols].fillna(0).astype("int64")

    agg = agg.reset_index()
    agg["dataset"] = dataset
    ec = agg["event_count"].to_numpy(dtype=float)
    ef = (agg["error_count"] + agg["fatal_count"]).to_numpy(dtype=float)
    agg["error_rate"] = np.divide(ef, ec, out=np.zeros_like(ec), where=ec > 0)
    return agg[METRIC_COLUMNS]


def _build_incidents(alerts: pd.DataFrame, dataset: str) -> pd.DataFrame:
    if alerts.empty:
        return pd.DataFrame(columns=INCIDENT_COLUMNS)

    rows: list[dict] = []
    if dataset == "bgl":
        gap = pd.Timedelta(INCIDENT_GAP["bgl"])
        alerts = alerts.sort_values(["component", "timestamp"])
        for comp, grp in alerts.groupby("component", sort=False):
            ts_arr = grp["timestamp"].tolist()
            at_arr = grp["alert_type"].tolist()
            id_arr = grp["event_id"].tolist()

            start_idx = 0
            for i in range(1, len(ts_arr) + 1):
                if i == len(ts_arr) or (ts_arr[i] - ts_arr[i - 1]) > gap:
                    s_ts = ts_arr[start_idx]
                    e_ts = ts_arr[i - 1]
                    types = sorted({str(t) for t in at_arr[start_idx:i] if t})
                    rows.append(
                        {
                            "incident_id": f"gt:bgl:{comp}:{s_ts:%Y%m%dT%H%M}",
                            "dataset": "bgl",
                            "component": str(comp),
                            "start_ts": s_ts,
                            "end_ts": e_ts,
                            "alert_count": i - start_idx,
                            "alert_types": types,
                            "first_event_id": str(id_arr[start_idx]),
                        }
                    )
                    start_idx = i
    else:
        for inst_id, grp in alerts.groupby("instance_id", sort=False):
            if not inst_id:
                continue
            grp = grp.sort_values("timestamp")
            err_rows = grp[grp["level"].isin(["WARNING", "ERROR", "FATAL"])]
            comp = str(err_rows["component"].iloc[0]) if not err_rows.empty else "nova-compute"
            s_ts = grp["timestamp"].min()
            rows.append(
                {
                    "incident_id": f"gt:openstack:{inst_id}",
                    "dataset": "openstack",
                    "component": comp,
                    "start_ts": s_ts,
                    "end_ts": grp["timestamp"].max(),
                    "alert_count": int(len(grp)),
                    "alert_types": ["injected_failure"],
                    "first_event_id": str(grp["event_id"].iloc[0]),
                }
            )

    inc_df = pd.DataFrame(rows, columns=INCIDENT_COLUMNS)
    if not inc_df.empty:
        inc_df = inc_df.sort_values("start_ts").reset_index(drop=True)
        if not inc_df["incident_id"].is_unique:
            inc_df["incident_id"] = [f"{iid}:{idx}" for idx, iid in enumerate(inc_df["incident_id"])]
    return inc_df


def _save_small_dataset(events: pd.DataFrame, dataset: str, source: str) -> None:
    events = events.sort_values("timestamp").reset_index(drop=True)
    events, templates = _assign_templates(events, dataset)
    metrics = _build_metrics(events, templates, dataset)
    incidents = _build_incidents(events.loc[events["is_alert"]].copy(), dataset)

    start_ts = events["timestamp"].min()
    end_ts = events["timestamp"].max()
    train_end = start_ts + TRAIN_FRACTION * (end_ts - start_ts)

    split = {
        "dataset": dataset,
        "source": source,
        "start": start_ts.isoformat(),
        "train_end": train_end.isoformat(),
        "end": (end_ts + pd.Timedelta(seconds=1)).isoformat(),
    }

    out_dir = processed_path(dataset, source, "events.parquet").parent
    out_dir.mkdir(parents=True, exist_ok=True)
    events[EVENT_COLUMNS].to_parquet(out_dir / "events.parquet", index=False)
    templates[TEMPLATE_COLUMNS].to_parquet(out_dir / "templates.parquet", index=False)
    metrics[METRIC_COLUMNS].to_parquet(out_dir / "metrics.parquet", index=False)
    incidents[INCIDENT_COLUMNS].to_parquet(out_dir / "incidents.parquet", index=False)
    (out_dir / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")

    n_train_inc = int((incidents["start_ts"] < train_end).sum()) if not incidents.empty else 0
    n_test_inc = int((incidents["start_ts"] >= train_end).sum()) if not incidents.empty else 0
    print(
        f"[{dataset}/{source}] events={len(events):,} templates={len(templates):,} "
        f"metrics={len(metrics):,} incidents={len(incidents)} (train={n_train_inc}, test={n_test_inc})"
    )


def build_bgl(zip_path: Path, chunk_size: int = 300_000, sample_limit: int = 2000) -> None:
    """Stream BGL.zip in chunks so all 4.7M rows build within low memory."""
    import functools
    import gc

    t0 = time.time()
    out_dir = processed_path("bgl", "full", "events.parquet").parent
    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "events.parquet"
    if events_path.exists():
        events_path.unlink()

    tpl_to_id: dict[str, str] = {}
    tpl_text_by_id: dict[str, str] = {}
    tpl_counts: Counter[str] = Counter()
    tpl_first: dict[str, pd.Timestamp] = {}
    tpl_last: dict[str, pd.Timestamp] = {}
    tpl_lvl_counts: dict[str, Counter[str]] = defaultdict(Counter)

    @functools.lru_cache(maxsize=50_000)
    def _classify_msg(msg: str) -> tuple[str, str]:
        tmpl = _mask_message(msg)
        tid = tpl_to_id.get(tmpl)
        if tid is None:
            tid = f"bgl_T{len(tpl_to_id) + 1}"
            tpl_to_id[tmpl] = tid
            tpl_text_by_id[tid] = tmpl
        return tid, tmpl

    metric_parts: list[pd.DataFrame] = []
    alert_parts: list[pd.DataFrame] = []
    sample_rows: list[pd.DataFrame] = []

    min_ts: pd.Timestamp | None = None
    max_ts: pd.Timestamp | None = None
    total_events = 0
    skipped = 0

    writer = pq.ParquetWriter(str(events_path), EVENT_ARROW_SCHEMA, compression="snappy")

    def _flush_chunk(buf: dict[str, list]) -> None:
        nonlocal min_ts, max_ts, total_events
        if not buf["line_no"]:
            return

        ts = pd.to_datetime(pd.Series(buf["ts_str"]), format="%Y-%m-%d-%H.%M.%S.%f", errors="coerce", utc=True)
        miss = ts.isna()
        if miss.any():
            ts.loc[miss] = pd.to_datetime(
                pd.to_numeric(pd.Series(buf["unix_str"])[miss], errors="coerce"),
                unit="s",
                utc=True,
            )

        valid_mask = ts.notna().to_numpy()
        if not valid_mask.any():
            return

        chunk_df = pd.DataFrame(
            {
                "event_id": [f"bgl:{n}" for n in buf["line_no"]],
                "dataset": "bgl",
                "line_no": np.array(buf["line_no"], dtype=np.int64),
                "timestamp": ts,
                "component": buf["component"],
                "location": buf["location"],
                "source": buf["source"],
                "level": buf["level"],
                "raw_level": buf["raw_level"],
                "template_id": buf["template_id"],
                "template": buf["template"],
                "message": buf["message"],
                "request_id": None,
                "instance_id": None,
                "latency_s": np.nan,
                "status_code": np.nan,
                "duration_s": np.nan,
                "is_alert": np.array(buf["is_alert"], dtype=bool),
                "alert_type": buf["alert_type"],
            }
        )
        if not valid_mask.all():
            chunk_df = chunk_df.loc[valid_mask].reset_index(drop=True)

        total_events += len(chunk_df)
        c_min = chunk_df["timestamp"].min()
        c_max = chunk_df["timestamp"].max()
        min_ts = c_min if min_ts is None else min(min_ts, c_min)
        max_ts = c_max if max_ts is None else max(max_ts, c_max)

        table = pa.Table.from_pandas(chunk_df[EVENT_COLUMNS], schema=EVENT_ARROW_SCHEMA, preserve_index=False)
        writer.write_table(table)
        del table

        step = max(1, 4_747_963 // sample_limit)
        sub_sample = chunk_df.iloc[::step]
        if not sub_sample.empty:
            sample_rows.append(sub_sample.copy())

        # Vectorized template stats
        t_agg = chunk_df.groupby("template_id", sort=False).agg(
            cnt=("event_id", "count"),
            t_min=("timestamp", "min"),
            t_max=("timestamp", "max"),
        )
        for tid_s, cnt, tmin, tmax in t_agg.itertuples(index=True):
            tpl_counts[str(tid_s)] += int(cnt)
            tpl_first[str(tid_s)] = tmin if str(tid_s) not in tpl_first else min(tpl_first[str(tid_s)], tmin)
            tpl_last[str(tid_s)] = tmax if str(tid_s) not in tpl_last else max(tpl_last[str(tid_s)], tmax)
        for (tid_s, lvl_s), cnt in chunk_df.groupby(["template_id", "level"], sort=False).size().items():
            tpl_lvl_counts[str(tid_s)][str(lvl_s)] += int(cnt)

        alerts = chunk_df.loc[chunk_df["is_alert"], ["event_id", "component", "timestamp", "alert_type"]]
        if not alerts.empty:
            alert_parts.append(alerts.copy())

        ws_col = chunk_df["timestamp"].dt.floor(WINDOW_BY_DATASET["bgl"])
        lvl = chunk_df["level"]
        msgs = chunk_df["message"].fillna("").astype(str)
        m_tmp = pd.DataFrame(
            {
                "window_start": ws_col,
                "component": chunk_df["component"],
                "template_id": chunk_df["template_id"],
                "event_count": 1,
                "info_count": (lvl == "INFO").astype("int64"),
                "warning_count": (lvl == "WARNING").astype("int64"),
                "error_count": (lvl == "ERROR").astype("int64"),
                "fatal_count": (lvl == "FATAL").astype("int64"),
                "corrected_error_count": (
                    msgs.str.contains("corrected", case=False, regex=False) | msgs.str.startswith("CE sym")
                ).astype("int64"),
                "alert_count": chunk_df["is_alert"].astype("int64"),
            }
        )
        m_chunk = m_tmp.groupby(["window_start", "component"], sort=False).agg(
            event_count=("event_count", "sum"),
            info_count=("info_count", "sum"),
            warning_count=("warning_count", "sum"),
            error_count=("error_count", "sum"),
            fatal_count=("fatal_count", "sum"),
            unique_templates=("template_id", "nunique"),
            corrected_error_count=("corrected_error_count", "sum"),
            alert_count=("alert_count", "sum"),
        ).reset_index()
        metric_parts.append(m_chunk)
        print(f"  chunk flushed: total={total_events:,} ({time.time() - t0:.1f}s)", flush=True)
        del chunk_df, m_tmp
        gc.collect()

    buf: dict[str, list] = defaultdict(list)
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("BGL.log") as f:
            for line_no, raw in enumerate(f, start=1):
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    continue
                parts = line.split(None, 9)
                if len(parts) < 9:
                    skipped += 1
                    continue

                label = parts[0]
                loc = parts[5]
                raw_lvl = parts[8]
                msg = parts[9] if len(parts) > 9 else ""
                tid, tmpl = _classify_msg(msg)

                buf["line_no"].append(line_no)
                buf["ts_str"].append(parts[4])
                buf["unix_str"].append(parts[1])
                buf["component"].append(_rack_from_location(loc))
                buf["location"].append(loc)
                buf["source"].append(parts[7])
                buf["raw_level"].append(raw_lvl)
                buf["level"].append(LEVEL_MAP.get(raw_lvl.upper(), "INFO"))
                buf["template_id"].append(tid)
                buf["template"].append(tmpl)
                buf["message"].append(msg)
                buf["is_alert"].append(label != "-")
                buf["alert_type"].append(None if label == "-" else label)

                if len(buf["line_no"]) >= chunk_size:
                    _flush_chunk(buf)
                    buf = defaultdict(list)

            if buf["line_no"]:
                _flush_chunk(buf)

    writer.close()
    print(f"Streamed BGL full events ({total_events:,}, skipped={skipped}) in {time.time() - t0:.1f}s", flush=True)

    tpl_rows = [
        {
            "template_id": tid,
            "dataset": "bgl",
            "template": tpl_text_by_id[tid],
            "count": int(tpl_counts[tid]),
            "first_seen": tpl_first[tid],
            "last_seen": tpl_last[tid],
            "dominant_level": tpl_lvl_counts[tid].most_common(1)[0][0],
        }
        for tid in tpl_counts
    ]
    templates_df = pd.DataFrame(tpl_rows, columns=TEMPLATE_COLUMNS)
    templates_df.to_parquet(out_dir / "templates.parquet", index=False)

    m_df = pd.concat(metric_parts, ignore_index=True).groupby(["window_start", "component"], sort=False).agg(
        event_count=("event_count", "sum"),
        info_count=("info_count", "sum"),
        warning_count=("warning_count", "sum"),
        error_count=("error_count", "sum"),
        fatal_count=("fatal_count", "sum"),
        unique_templates=("unique_templates", "max"),
        corrected_error_count=("corrected_error_count", "sum"),
        alert_count=("alert_count", "sum"),
    )
    m_df["new_template_count"] = 0
    m_df["latency_p95_s"] = np.nan
    m_df["http_4xx_count"] = 0
    m_df["http_5xx_count"] = 0
    m_df["duration_p95_s"] = np.nan

    m_df = m_df.reset_index()
    m_df["dataset"] = "bgl"
    ec = m_df["event_count"].to_numpy(dtype=float)
    ef = (m_df["error_count"] + m_df["fatal_count"]).to_numpy(dtype=float)
    m_df["error_rate"] = np.divide(ef, ec, out=np.zeros_like(ec), where=ec > 0)
    m_df = m_df.sort_values(["window_start", "component"]).reset_index(drop=True)
    m_df[METRIC_COLUMNS].to_parquet(out_dir / "metrics.parquet", index=False)

    all_alerts = pd.concat(alert_parts, ignore_index=True) if alert_parts else pd.DataFrame()
    incidents_df = _build_incidents(all_alerts, "bgl")
    incidents_df[INCIDENT_COLUMNS].to_parquet(out_dir / "incidents.parquet", index=False)

    assert min_ts is not None and max_ts is not None
    train_end = min_ts + TRAIN_FRACTION * (max_ts - min_ts)
    split = {
        "dataset": "bgl",
        "source": "full",
        "start": min_ts.isoformat(),
        "train_end": train_end.isoformat(),
        "end": (max_ts + pd.Timedelta(seconds=1)).isoformat(),
    }
    (out_dir / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")

    n_train_inc = int((incidents_df["start_ts"] < train_end).sum()) if not incidents_df.empty else 0
    n_test_inc = int((incidents_df["start_ts"] >= train_end).sum()) if not incidents_df.empty else 0
    print(
        f"[bgl/full] events={total_events:,} templates={len(templates_df):,} "
        f"metrics={len(m_df):,} incidents={len(incidents_df)} (train={n_train_inc}, test={n_test_inc})",
        flush=True,
    )

    if sample_rows:
        sample_df = pd.concat(sample_rows, ignore_index=True).head(sample_limit)
        _save_small_dataset(sample_df, "bgl", "sample")


def build_openstack(tar_path: Path, sample_limit: int = 2000) -> None:
    t0 = time.time()
    records: list[dict] = []
    labels: set[str] = set()

    with tarfile.open(tar_path, "r:gz") as tf:
        lbl_f = tf.extractfile("anomaly_labels.txt")
        if lbl_f is not None:
            for line in lbl_f.read().decode("utf-8", errors="replace").splitlines():
                s = line.strip()
                if re.fullmatch(r"[0-9a-f-]{36}", s):
                    labels.add(s)

        for tag, fname in [
            ("normal1", "openstack_normal1.log"),
            ("normal2", "openstack_normal2.log"),
            ("abnormal", "openstack_abnormal.log"),
        ]:
            f = tf.extractfile(fname)
            if f is None:
                continue
            for line_no, raw in enumerate(f, start=1):
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                m = OS_LINE_RE.match(line)
                if not m:
                    continue
                fname_col, ts_str, raw_lvl, logger, ctx, msg = m.groups()
                service = fname_col.split(".log", 1)[0]
                req_m = REQ_RE.search(ctx)
                inst_m = INSTANCE_RE.search(msg)
                lat_m = LATENCY_RE.search(msg)
                st_m = STATUS_RE.search(msg)
                dur_m = DURATION_RE.search(msg)

                inst_id = inst_m.group(1) if inst_m else None
                is_alert = bool(inst_id and inst_id in labels)

                records.append(
                    {
                        "event_id": f"openstack:{tag}:{line_no}",
                        "dataset": "openstack",
                        "line_no": line_no,
                        "ts_str": ts_str,
                        "component": service,
                        "location": service,
                        "source": logger,
                        "level": LEVEL_MAP.get(raw_lvl.upper(), "INFO"),
                        "raw_level": raw_lvl,
                        "message": msg,
                        "request_id": req_m.group(1) if req_m else None,
                        "instance_id": inst_id,
                        "latency_s": float(lat_m.group(1)) if lat_m else np.nan,
                        "status_code": float(st_m.group(1)) if st_m else np.nan,
                        "duration_s": float(dur_m.group(1)) if dur_m else np.nan,
                        "is_alert": is_alert,
                        "alert_type": "injected_failure" if is_alert else None,
                    }
                )

    print(f"Parsed OpenStack raw lines: {len(records):,} (labels={len(labels)}) in {time.time() - t0:.1f}s")
    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["ts_str"], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce", utc=True)
    df = df.dropna(subset=["timestamp"]).drop(columns=["ts_str"])

    sample_df = df.sort_values("timestamp").head(sample_limit).copy()
    _save_small_dataset(sample_df, "openstack", "sample")
    _save_small_dataset(df, "openstack", "full")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["bgl", "openstack", "all"], default="all")
    args = parser.parse_args()

    bgl_zip = Path(r"d:\bosch_1\BGL.zip")
    os_tar = Path(r"d:\bosch_1\OpenStack.tar.gz")
    if args.dataset in ("openstack", "all") and os_tar.exists():
        build_openstack(os_tar)
    if args.dataset in ("bgl", "all") and bgl_zip.exists():
        build_bgl(bgl_zip)


if __name__ == "__main__":
    main()
