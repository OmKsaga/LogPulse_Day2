"""Deterministic toy fixtures for Sentinel unit and integration tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from logpulse.config import WINDOW_BY_DATASET
from logpulse.contracts import EVENT_COLUMNS, METRIC_COLUMNS


_DATASET_DEFAULTS = {
    "bgl": {
        "components": ["R02", "R04"],
        "locations": ["R02-M1-N0-C:J12-U11", "R04-M1-N4-I:J18-U11"],
        "sources": ["KERNEL", "APP"],
        "default_start": "2005-06-01 00:00:00+00:00",
        "templates": [
            ("bgl_T1", "INFO", "instruction cache parity error corrected", "instruction cache parity error corrected"),
            ("bgl_T2", "INFO", "ciod: generated <*> core files for program <*>", "ciod: generated 1 core files for program /bgl/app"),
            ("bgl_T3", "WARNING", "CE sym <*>, at <*>, mask <*>", "CE sym 2, at 0x0b85f400, mask 0x08"),
            ("bgl_T4", "ERROR", "idoproxydb hit ASSERT condition: ASSERT expression=<*>", "idoproxydb hit ASSERT condition: ASSERT expression=0"),
        ],
        "new_template": ("bgl_T99", "FATAL", "data TLB error interrupt at <*>", "data TLB error interrupt at 0xdeadbeef"),
        "alert_type": "KERNDTLB",
    },
    "openstack": {
        "components": ["nova-compute", "nova-api"],
        "locations": ["nova-compute", "nova-api"],
        "sources": ["nova.compute.manager", "nova.osapi_compute.wsgi.server"],
        "default_start": "2017-05-15 00:00:00+00:00",
        "templates": [
            ("openstack_T1", "INFO", "[instance: <*>] VM Started (Lifecycle Event)", "[instance: 544fd51c-4edc-4780-baae-ba1d80a0acfc] VM Started (Lifecycle Event)"),
            ("openstack_T2", "INFO", '"GET /v2/<*>/servers/detail HTTP/1.1" status: 200 len: <*> time: <*>', '"GET /v2/54fadb412c4e40cdbaed9335e4c35a9e/servers/detail HTTP/1.1" status: 200 len: 1893 time: 0.2477829'),
            ("openstack_T3", "WARNING", "Unknown base file: <*>", "Unknown base file: /var/lib/nova/instances/_base/abc123"),
            ("openstack_T4", "ERROR", "[instance: <*>] Failed to allocate network(s)", "[instance: ae651dff-c7ad-43d6-ac96-bbcd820ccca8] Failed to allocate network(s)"),
        ],
        "new_template": ("openstack_T99", "ERROR", "Unexpected vif_type=<*> on host <*>", "Unexpected vif_type=binding_failed on host cp-1"),
        "alert_type": "injected_failure",
    },
}


def _to_utc_timestamp(ts: str) -> pd.Timestamp:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        return parsed.tz_localize("UTC")
    return parsed.tz_convert("UTC")


def _validate_dataset(dataset: str) -> dict:
    if dataset not in _DATASET_DEFAULTS:
        raise ValueError(f"Unsupported dataset {dataset!r}; expected one of {tuple(_DATASET_DEFAULTS)}")
    return _DATASET_DEFAULTS[dataset]


def _is_busy_hour(hour: int) -> bool:
    return 8 <= hour <= 17


def make_toy_metrics(
    dataset: str = "bgl",
    days: int = 3,
    spike_at: str | None = "2005-06-02 10:00",
) -> pd.DataFrame:
    """Create a deterministic toy metrics DataFrame matching METRIC_COLUMNS.

    Includes two components, an hour-of-day rhythm (busy 08:00-17:59 UTC),
    and an optional injected spike at ``spike_at`` on the primary component.
    """
    cfg = _validate_dataset(dataset)
    freq = WINDOW_BY_DATASET[dataset]
    rng = np.random.default_rng(42)

    if spike_at is not None:
        spike_ts = _to_utc_timestamp(spike_at).floor(freq)
        start_ts = (spike_ts - pd.Timedelta(days=1)).normalize()
    else:
        spike_ts = None
        start_ts = _to_utc_timestamp(cfg["default_start"]).normalize()

    end_ts = start_ts + pd.Timedelta(days=days)
    windows = pd.date_range(start=start_ts, end=end_ts, freq=freq, inclusive="left", tz="UTC")

    rows: list[dict] = []
    primary_comp = cfg["components"][0]

    for comp_idx, comp in enumerate(cfg["components"]):
        for w_ts in windows:
            busy = _is_busy_hour(w_ts.hour)
            if busy:
                event_count = int(42 + rng.integers(-4, 5) + comp_idx * 4)
                error_count = int(2 + rng.integers(0, 2))
                warning_count = int(5 + rng.integers(-1, 2))
                fatal_count = 0
                unique_templates = 4
            else:
                event_count = int(10 + rng.integers(-2, 3) + comp_idx * 2)
                error_count = int(rng.integers(0, 2))
                warning_count = int(1 + rng.integers(0, 2))
                fatal_count = 0
                unique_templates = 3

            corrected_error_count = int(rng.integers(0, 2)) if dataset == "bgl" else 0
            latency_p95_s = float(0.24 + (0.06 if busy else 0.0) + rng.uniform(-0.02, 0.02)) if dataset == "openstack" else float("nan")
            duration_p95_s = float(14.0 + (4.0 if busy else 0.0) + rng.uniform(-1.5, 1.5)) if dataset == "openstack" else float("nan")
            http_4xx_count = int(1 if (dataset == "openstack" and busy) else 0)
            http_5xx_count = 0
            new_template_count = 0
            alert_count = 0

            # Inject a sharp multi-signal spike on the primary component at spike_ts
            if spike_ts is not None and comp == primary_comp and w_ts == spike_ts:
                event_count = 240
                error_count = 48
                fatal_count = 12
                warning_count = 15
                unique_templates = 6
                new_template_count = 1
                alert_count = 20
                if dataset == "bgl":
                    corrected_error_count = 18
                else:
                    latency_p95_s = 3.8
                    duration_p95_s = 125.0
                    http_5xx_count = 9

            info_count = max(0, event_count - warning_count - error_count - fatal_count)
            error_rate = (error_count + fatal_count) / event_count if event_count > 0 else 0.0

            rows.append(
                {
                    "window_start": w_ts,
                    "dataset": dataset,
                    "component": comp,
                    "event_count": int(event_count),
                    "info_count": int(info_count),
                    "warning_count": int(warning_count),
                    "error_count": int(error_count),
                    "fatal_count": int(fatal_count),
                    "error_rate": float(error_rate),
                    "unique_templates": int(unique_templates),
                    "new_template_count": int(new_template_count),
                    "corrected_error_count": int(corrected_error_count),
                    "latency_p95_s": latency_p95_s,
                    "http_4xx_count": int(http_4xx_count),
                    "http_5xx_count": int(http_5xx_count),
                    "duration_p95_s": duration_p95_s,
                    "alert_count": int(alert_count),
                }
            )

    df = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    df["window_start"] = pd.to_datetime(df["window_start"], utc=True)
    return df


def make_toy_events(
    dataset: str = "bgl",
    n: int = 2000,
    new_template_at: str | None = None,
) -> pd.DataFrame:
    """Create a deterministic toy events DataFrame matching EVENT_COLUMNS.

    Includes two components, an hour-of-day rhythm, one injected error spike,
    and one never-seen template (placed at ``new_template_at`` or in the final 10%).
    """
    cfg = _validate_dataset(dataset)
    if n < 20:
        raise ValueError("n must be at least 20 to include spike, rhythm, and new template")

    rng = np.random.default_rng(123)
    start_ts = _to_utc_timestamp(cfg["default_start"])
    span_hours = 72  # 3 days, matching make_toy_metrics(days=3)

    if new_template_at is not None:
        new_tpl_ts = _to_utc_timestamp(new_template_at)
        if new_tpl_ts < start_ts or new_tpl_ts >= start_ts + pd.Timedelta(hours=span_hours):
            start_ts = (new_tpl_ts - pd.Timedelta(days=2)).normalize()
    else:
        new_tpl_ts = start_ts + pd.Timedelta(hours=int(span_hours * 0.85), minutes=15)

    spike_ts = start_ts + pd.Timedelta(days=1, hours=10)

    # Hourly weights create a clear daily rhythm (busy 08:00-17:59 vs quiet hours)
    hour_offsets = np.arange(span_hours)
    weights = np.array([4.0 if _is_busy_hour(int(h % 24)) else 1.0 for h in hour_offsets], dtype=float)
    probs = weights / weights.sum()

    n_spike = max(10, min(40, n // 40))
    n_new = 1
    n_normal = n - n_spike - n_new

    chosen_hours = rng.choice(hour_offsets, size=n_normal, p=probs)
    chosen_secs = rng.integers(0, 3600, size=n_normal)
    normal_times = [start_ts + pd.Timedelta(hours=int(h), seconds=int(s)) for h, s in zip(chosen_hours, chosen_secs)]

    spike_times = [spike_ts + pd.Timedelta(seconds=int(i * 3)) for i in range(n_spike)]
    all_times = normal_times + spike_times + [new_tpl_ts]
    kinds = (["normal"] * n_normal) + (["spike"] * n_spike) + ["new_template"]

    order = np.argsort(np.array([t.value for t in all_times]))
    rows: list[dict] = []
    templates = cfg["templates"]
    new_tpl_id, new_tpl_lvl, new_tpl_text, new_tpl_msg = cfg["new_template"]

    for idx, orig_pos in enumerate(order):
        ts = all_times[orig_pos]
        kind = kinds[orig_pos]
        line_no = idx + 1

        if kind == "normal":
            comp_idx = int(idx % 2)
            tpl_idx = int(rng.choice([0, 1, 2, 3], p=[0.50, 0.30, 0.15, 0.05]))
            tpl_id, level, tpl_text, msg = templates[tpl_idx]
            is_alert = False
            alert_type = None
        elif kind == "spike":
            comp_idx = 0
            tpl_id, level, tpl_text, msg = templates[3]
            level = "FATAL" if dataset == "bgl" else "ERROR"
            is_alert = True
            alert_type = cfg["alert_type"]
        else:
            comp_idx = 0
            tpl_id, level, tpl_text, msg = new_tpl_id, new_tpl_lvl, new_tpl_text, new_tpl_msg
            is_alert = True
            alert_type = cfg["alert_type"]

        comp = cfg["components"][comp_idx]
        loc = cfg["locations"][comp_idx]
        src = cfg["sources"][comp_idx]
        event_id = f"{dataset}:{line_no}" if dataset == "bgl" else f"openstack:toy:{line_no}"

        request_id = None
        instance_id = None
        latency_s = float("nan")
        status_code = float("nan")
        duration_s = float("nan")

        if dataset == "openstack":
            request_id = f"req-00000000-0000-0000-0000-{line_no:012d}"
            instance_id = "544fd51c-4edc-4780-baae-ba1d80a0acfc" if comp_idx == 0 else "ae651dff-c7ad-43d6-ac96-bbcd820ccca8"
            if comp == "nova-api":
                status_code = 500.0 if kind in ("spike", "new_template") else 200.0
                latency_s = 3.2 if kind == "spike" else float(0.22 + rng.uniform(0.0, 0.08))
            elif kind == "spike":
                duration_s = 110.0

        rows.append(
            {
                "event_id": event_id,
                "dataset": dataset,
                "line_no": int(line_no),
                "timestamp": ts,
                "component": comp,
                "location": loc,
                "source": src,
                "level": level,
                "raw_level": level,
                "template_id": tpl_id,
                "template": tpl_text,
                "message": msg,
                "request_id": request_id,
                "instance_id": instance_id,
                "latency_s": latency_s,
                "status_code": status_code,
                "duration_s": duration_s,
                "is_alert": bool(is_alert),
                "alert_type": alert_type,
            }
        )

    df = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df
