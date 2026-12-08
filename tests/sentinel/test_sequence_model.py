"""Unit tests for Phase 5: NGramModel, build_sequences, and SEQUENCE_SURPRISE."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from logpulse.agents.sentinel.detectors import detect_sequence_surprise
from logpulse.agents.sentinel.sequence_model import (
    NGramModel,
    build_sequences,
    build_training_sequences,
)
from logpulse.contracts import DetectorType
from tests.sentinel.fixtures import make_toy_events


def test_ngram_model_fit_surprise_and_persistence(tmp_path: Path) -> None:
    normal_seq = ["T1", "T2", "T3"] * 10
    model = NGramModel(n=3, smoothing=0.01).fit([normal_seq for _ in range(5)])

    p_expected = model.next_prob(("T1", "T2"), "T3")
    p_unseen = model.next_prob(("T1", "T2"), "T99")
    assert p_expected > p_unseen

    s_normal = model.surprise(["T1", "T2", "T3", "T1", "T2", "T3"])
    s_weird = model.surprise(["T3", "T1", "T99", "T2", "T99", "T1"])
    assert s_weird > 2.0 * s_normal
    assert model.threshold > 0

    pkl = tmp_path / "ngram.pkl"
    model.save(pkl)
    loaded = NGramModel.load(pkl)
    assert loaded.surprise(["T3", "T1", "T99"]) == pytest.approx(model.surprise(["T3", "T1", "T99"]))
    assert loaded.threshold == pytest.approx(model.threshold)


def test_build_sequences_truncation_and_openstack_fallback() -> None:
    df = pd.DataFrame(
        [
            {"timestamp": "2017-05-16 00:00:01+00:00", "component": "nova-compute", "instance_id": "vm-1", "template_id": "T1"},
            {"timestamp": "2017-05-16 00:00:02+00:00", "component": "nova-compute", "instance_id": "vm-1", "template_id": "T2"},
            {"timestamp": "2017-05-16 00:00:03+00:00", "component": "nova-compute", "instance_id": "vm-1", "template_id": "T3"},
            {"timestamp": "2017-05-16 00:00:04+00:00", "component": "nova-api", "instance_id": None, "template_id": "T4"},
        ]
    )
    seqs = build_sequences(df, by="instance_id", max_len=2)
    assert seqs["vm-1"] == ["T2", "T3"]
    assert seqs["nova-api"] == ["T4"]


@pytest.mark.parametrize("dataset", ["bgl", "openstack"])
def test_detect_sequence_surprise_on_toy_events(dataset: str) -> None:
    events = make_toy_events(dataset=dataset, n=2000)
    # Use predictable normal sequence on train slice
    comp = "R02" if dataset == "bgl" else "nova-compute"
    train_events = events.iloc[:1200].copy()
    train_events["template_id"] = [f"{dataset}_T{(i % 2) + 1}" for i in range(len(train_events))]
    train_seqs = build_training_sequences(train_events, dataset=dataset, max_len=30)

    model = NGramModel(n=3, smoothing=0.01).fit(train_seqs)

    # Create a test window with an unseen/surprising sequence
    base_ts = pd.Timestamp("2005-06-03 10:00:00+00:00") if dataset == "bgl" else pd.Timestamp("2017-05-17 10:00:00+00:00")
    weird_rows = pd.DataFrame(
        [
            {
                "event_id": f"{dataset}:weird:{i}",
                "dataset": dataset,
                "timestamp": base_ts + pd.Timedelta(seconds=i * 5),
                "component": comp,
                "instance_id": "vm-weird" if dataset == "openstack" else None,
                "template_id": tpl,
                "is_alert": True,
                "alert_type": "injected",
            }
            for i, tpl in enumerate([f"{dataset}_T99", f"{dataset}_T4", f"{dataset}_T98", f"{dataset}_T99", f"{dataset}_T4"])
        ]
    )

    anomalies = detect_sequence_surprise(weird_rows, model, threshold=model.threshold)
    assert len(anomalies) == 1
    anom = anomalies[0]
    assert anom.detector == DetectorType.SEQUENCE_SURPRISE
    assert anom.component == comp
    assert anom.score > 4.0
    assert anom.metric_name == "sequence"

    # Leak check: dropping is_alert/alert_type gives identical results
    assert detect_sequence_surprise(weird_rows.drop(columns=["is_alert", "alert_type"]), model, threshold=model.threshold) == anomalies
