# LogPulse report: openstack / sample

_Generated 2026-12-07 18:51 UTC. Day 2 sections use demo data until the Oracle and Advisor are merged._

## Summary

- Anomalies detected: **51**
- Skeptic verdicts: CONFIRMED 17, NEEDS_MORE_EVIDENCE 0, DISMISSED 27
- Incidents: **4** · Predictions: **1** · Recommendations: **1**
- Route: sentinel → skeptic → sentinel → oracle

## Service health

| Component | Status | Risk | Failure window |
|---|---|---|---|
| nova-compute | critical | 95% | 0–8 min |

## Predicted incidents

### nova-compute: HIGH risk (95%)

nova-compute: risk 95% (HIGH). Failure DNA fp:001 3/3 steps matched (historically 86% ended in failure). 17 confirmed anomalies (17 CRITICAL). Expected failure in 0–8 min (90% range).

- `openstack:abnormal:16757` 2017-05-14T21:43:42 INFO: [instance: <UUID>] Deleting instance files /var/lib/nova/instances/a445709b-6ad0-40ec-8860-bec60b6ca0c2_del
- `openstack:abnormal:16755` 2017-05-14T21:43:41 INFO: [instance: <UUID>] Instance destroyed successfully.
- `openstack:abnormal:16753` 2017-05-14T21:43:41 INFO: [instance: <UUID>] Terminating instance

## Root cause

### inc:openstack:20170514T2139:0

Components: nova-compute

1. **nova-compute** (score 1.00): nova-compute shows its first anomaly at 21:39; 7 of 7 anomalies in this incident; strongest: nova-compute duration_p95_s 51.46s vs typical 20.61s (z=61.7) at 21:43.

### inc:openstack:20170514T2101:1

Components: nova-compute

1. **nova-compute** (score 1.00): nova-compute shows its first anomaly at 21:01; 6 of 6 anomalies in this incident; strongest: nova-compute duration_p95_s 42.66s vs typical 20.61s (z=44.1) at 21:08.

### inc:openstack:20170514T2119:2

Components: nova-compute

1. **nova-compute** (score 1.00): nova-compute shows its first anomaly at 21:19; 2 of 2 anomalies in this incident; strongest: nova-compute sequence surprise 2.01 vs threshold 0.66 (score=12.3) at 21:19.

## Recommended actions

### Inspect the failing VM's host and re-schedule the instance (nova-compute)

Risk HIGH · confidence 87% · recovery ~25 min · human approval required

1. Open the instance's event history on nova-compute
2. Check the hypervisor log on its host for errors at the same time
3. Re-schedule the instance to another host if it is stuck

_Why:_ nova-compute risk 95% (HIGH), failure expected in 0–8 min; root cause nova-compute (score 1.00). Evidence: [openstack:abnormal:16757] [openstack:abnormal:16755]

## Early-warning signals

- none found

## Scorecard

- False alarms: 30 → 8 after the Skeptic (73% fewer)
- Median lead time: 21.0 min (baseline None min) — demo value

## Agent workflow

- **advisor_route → sentinel**: Alerts needing more evidence: 28. Ask Sentinel to widen the lookback by 10 minutes.
- **advisor_route → oracle**: Skeptic confirmed 17 alert(s). Send them to Oracle for correlation.
