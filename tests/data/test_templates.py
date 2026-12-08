"""Tests for logpulse.data.templates (Person 1, Phase 4)."""
from __future__ import annotations

import pandas as pd
import pytest

from logpulse.config import RAW_DIR
from logpulse.contracts import EVENT_COLUMNS, TEMPLATE_COLUMNS
from logpulse.data.bgl_parser import parse_bgl_file
from logpulse.data.openstack_parser import parse_openstack_files
from logpulse.data.templates import assign_templates, mask_message, refine_templates


@pytest.mark.parametrize("raw, masked", [
    ('10.11.10.1 "GET /v2/54fadb412c4e40cdbaed9335e4c35a9e/servers/detail?all_tenants=True HTTP/1.1" '
     "status: 200 len: 1893 time: 0.2477829",
     '<*> "GET <*> HTTP/<*>" status: <*> len: <*> time: <*>'),
    ("10.11.10.1,10.11.21.137 x", "<*> x"),                                          # IP list collapses
    ("[instance: b9000564-fe1a-409b-b8cc-1e88b294cd1d] VM Started (Lifecycle Event)",
     "[instance: <*>] VM Started (Lifecycle Event)"),
    ("Unknown base file: /var/lib/nova/instances/_base/a489c868f0c37da93b76227c91bb03908ac0e742",
     "Unknown base file: <*>"),
    ("fpr5=0x3ff00000 407497d1 7ae147ae 4011ae14", "fpr5=<*> <*> <*> <*>"),            # bare hex words
    ("r00:001fdc08 r01:1eeeeeee", "r00:<*> r01:<*>"),
    ("status=M Thu Sep 22 13:55:44 PDT 2005", "status=M <*> <*> <*>:<*>:<*> PDT <*>"),
    ("instruction cache parity error corrected", "instruction cache parity error corrected"),
    ("3 ddr error(s) detected and corrected on rank 0, symbol 24 over 1340 seconds",
     "<*> ddr error(s) detected and corrected on rank <*>, symbol <*> over <*> seconds"),
])
def test_mask_message(raw, masked):
    assert mask_message(raw) == masked


def test_plain_words_are_not_masked():
    assert mask_message("added decade facade") == "added decade facade"


def test_refine_splits_low_cardinality_words_only():
    masked = ["VM Started now", "VM Stopped now", "user alice now", "user bob now", "user carol now"]
    drain = {1: "VM <*> now", 2: "user <*> now"}
    out = refine_templates(masked, [1, 1, 2, 2, 2], drain)
    assert out[:2] == ["VM Started now", "VM Stopped now"]
    assert out[2:] == ["user alice now", "user bob now", "user carol now"]   # 3 values <= MAX_SPLIT_VALUES

    many = [f"user {n} now" for n in ["ann", "bo", "cy", "di", "ed", "fay", "gus", "hal", "ivy"]]
    assert set(refine_templates(many, [2] * len(many), drain)) == {"user <*> now"}   # 9 values: a variable

    mixed = ["VM Started now", "VM <*> now"]                                       # slot already masked once
    assert set(refine_templates(mixed, [1, 1], drain)) == {"VM <*> now"}


def _events(messages: list[str], levels: list[str] | None = None) -> pd.DataFrame:
    n = len(messages)
    return pd.DataFrame({
        "event_id": [f"x:{i}" for i in range(n)], "dataset": "bgl", "line_no": range(1, n + 1),
        "timestamp": pd.date_range("2005-06-01", periods=n, freq="min", tz="UTC"),
        "component": "R00", "location": "R00-M0", "source": "KERNEL",
        "level": levels or ["INFO"] * n, "raw_level": levels or ["INFO"] * n,
        "message": messages, "request_id": None, "instance_id": None,
        "latency_s": float("nan"), "status_code": float("nan"), "duration_s": float("nan"),
        "is_alert": False, "alert_type": None,
    })


def test_assign_templates_ids_and_table():
    msgs = ["instruction cache parity error corrected",
            "3 ddr error(s) detected and corrected on rank 0, symbol 24 over 1340 seconds",
            "instruction cache parity error corrected",
            "7 ddr error(s) detected and corrected on rank 1, symbol 3 over 9 seconds",
            "data TLB error interrupt",
            ""]
    levels = ["INFO", "INFO", "INFO", "WARNING", "FATAL", "FATAL"]
    events, table = assign_templates(_events(msgs, levels), "bgl")

    assert list(events.columns) == EVENT_COLUMNS
    assert list(table.columns) == TEMPLATE_COLUMNS
    assert list(events["template_id"].astype(str)) == ["bgl_T1", "bgl_T2", "bgl_T1", "bgl_T2", "bgl_T3", "bgl_T4"]
    assert events["template"].iloc[1] == "<*> ddr error(s) detected and corrected on rank <*>, symbol <*> over <*> seconds"
    assert events["template"].iloc[5] == ""                                      # empty BGL message kept

    assert list(table["template_id"]) == ["bgl_T1", "bgl_T2", "bgl_T3", "bgl_T4"]
    assert table["count"].tolist() == [2, 2, 1, 1] and table["count"].sum() == len(events)
    t2 = table.set_index("template_id").loc["bgl_T2"]
    assert t2["first_seen"] == events["timestamp"].iloc[1] and t2["last_seen"] == events["timestamp"].iloc[3]
    assert table.set_index("template_id").loc["bgl_T3", "dominant_level"] == "FATAL"
    assert (table["dataset"] == "bgl").all()


def test_assign_templates_is_deterministic_and_keeps_input():
    df = _events(["a 1", "b c", "a 2", "b c"])
    e1, t1 = assign_templates(df, "bgl")
    e2, t2 = assign_templates(df, "bgl")
    assert t1.equals(t2) and (e1["template_id"] == e2["template_id"]).all()
    assert "template_id" not in df.columns                                       # input not mutated


def test_empty_frame():
    events, table = assign_templates(_events([]), "bgl")
    assert len(events) == 0 and len(table) == 0 and list(table.columns) == TEMPLATE_COLUMNS


def _grouping_accuracy(ours: pd.Series, ref: pd.Series) -> float:
    """Share of lines whose group equals a reference group exactly (standard log-parsing metric)."""
    ours, ref = ours.reset_index(drop=True), ref.reset_index(drop=True)
    ref_sizes = ref.value_counts()
    ok = 0
    for _, idx in ours.groupby(ours).groups.items():
        r = ref.loc[idx].unique()
        if len(r) == 1 and ref_sizes[r[0]] == len(idx):
            ok += len(idx)
    return ok / len(ours)


SAMPLES = [
    ("bgl", RAW_DIR / "bgl" / "BGL_2k.log", 0.98),
    ("openstack", RAW_DIR / "openstack" / "OpenStack_2k.log", 0.98),
]


@pytest.mark.parametrize("dataset, path, min_ga", SAMPLES)
def test_grouping_accuracy_vs_loghub(dataset, path, min_ga):
    ref_path = path.with_name(path.name + "_structured.csv")
    if not ref_path.exists():
        pytest.skip("run scripts/p1_download_data.py --samples first")
    df = parse_bgl_file(path) if dataset == "bgl" else parse_openstack_files([path])
    events, table = assign_templates(df, dataset)
    events = events.sort_values("line_no")
    ref = pd.read_csv(ref_path).sort_values("LineId")
    assert len(ref) == len(events)
    assert _grouping_accuracy(events["template_id"].astype(str), ref["EventId"]) >= min_ga
    n_ref = ref["EventId"].nunique()
    assert 0.8 * n_ref <= len(table) <= 1.2 * n_ref
