"""Operator playbooks for BGL and OpenStack incidents."""
import re
from dataclasses import dataclass

from logpulse.contracts import DetectorType, RiskLevel


@dataclass(frozen=True)
class Playbook:
    key: str
    dataset: str
    match_keywords: tuple[str, ...]
    match_detectors: tuple[DetectorType, ...]
    title: str
    steps: tuple[str, ...]
    expected_impact: str
    expected_recovery_minutes: float
    risk: RiskLevel


PLAYBOOKS: tuple[Playbook, ...] = (
    Playbook(
        "bgl.memory_hardware", "bgl", ("ddr", "ce sym", "parity", "corrected"),
        (DetectorType.CORRECTED_ERROR_TREND,), "Investigate rising memory errors on {component}",
        ("Identify the affected node card and review its error history.",
         "If diagnostics confirm a hardware fault, coordinate draining and replacing the card."),
        "Limit repeated memory faults and protect running jobs.", 60, RiskLevel.HIGH,
    ),
    Playbook(
        "bgl.kernel_tlb_storage", "bgl", ("tlb", "data storage interrupt", "machine check"), (),
        "Investigate failing compute nodes on {component}",
        ("Confirm which compute nodes reported the fault and save their diagnostics.",
         "Coordinate isolation of the affected nodes and reschedule disrupted jobs if needed."),
        "Keep affected nodes out of new jobs while the fault is investigated.", 45, RiskLevel.HIGH,
    ),
    Playbook(
        "bgl.io_daemon", "bgl", ("ciod", "control stream", "message prefix"), (),
        "Inspect the I/O daemon and links on {component}",
        ("Check I/O node link health and determine which jobs depend on the node.",
         "If the daemon is unresponsive, coordinate an approved restart with the I/O on-call engineer."),
        "Restore the I/O path while limiting disruption to active jobs.", 30, RiskLevel.MEDIUM,
    ),
    Playbook(
        "bgl.control_system", "bgl", ("idoproxy", "mmcs", "assert"), (),
        "Escalate the control-system fault on {component}",
        ("Preserve the nearby MMCS logs and record which racks are affected.",
         "Ask the control-system on-call engineer to investigate the assertion."),
        "Give the control-system engineer the context needed to isolate the fault.", 30, RiskLevel.MEDIUM,
    ),
    Playbook(
        "openstack.spawn_slow", "openstack", ("took", "spawn", "duration", "image cache"),
        (DetectorType.LATENCY_SPIKE,), "Investigate slow operations on {component}",
        ("Check compute host load, VM build durations, and image cache health.",
         "If a host is degraded, coordinate routing new builds to a healthy host."),
        "Reduce VM build delays while the affected host is investigated.", 30, RiskLevel.MEDIUM,
    ),
    Playbook(
        "openstack.api_errors", "openstack", ("status: 5", "http_5xx_count", "database connection"),
        (DetectorType.ERROR_BURST,), "Investigate API errors on {component}",
        ("Check Nova API worker health and the database connection pool.",
         "Compare request failure rates before and after any approved mitigation."),
        "Identify a likely source of server errors and verify recovery.", 30, RiskLevel.HIGH,
    ),
    Playbook(
        "openstack.instance_lifecycle", "openstack", ("instance", "lifecycle", "terminate", "sync"), (),
        "Inspect the affected VM host on {component}",
        ("Trace the affected VM across API and compute logs and check its host state.",
         "If the host is unhealthy, coordinate rescheduling after checking the VM's current state."),
        "Restore service for the affected VM while preserving its state.", 45, RiskLevel.MEDIUM,
    ),
)

GENERIC_PLAYBOOK = Playbook(
    "generic.diagnostics", "*", (), (), "Review diagnostics for {component}",
    ("Review the cited events with the on-call engineer and confirm the affected component.",
     "Check whether the issue is ongoing before approving any change."),
    "Narrow the investigation and avoid a premature change.", 30, RiskLevel.LOW,
)


def match_playbooks(
    dataset: str, texts: list[str], detectors: list[DetectorType],
) -> list[tuple[Playbook, float]]:
    corpus = "\n".join(texts).lower()
    matches = []
    for playbook in PLAYBOOKS:
        if playbook.dataset != dataset:
            continue
        keywords = sum(
            bool(re.search(r"(?<!\w)" + re.escape(word) + (r"\d{2}\b" if word == "status: 5" else r"\b"),
                           corpus))
            for word in playbook.match_keywords
        )
        detector_match = bool(set(playbook.match_detectors).intersection(detectors))
        if keywords or detector_match:
            matches.append((playbook, min(1.0, 0.60 + 0.10 * keywords + 0.15 * detector_match)))
    return sorted(matches, key=lambda match: -match[1]) or [(GENERIC_PLAYBOOK, 0.40)]
