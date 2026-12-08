# Data layer — Data notes (Person 1)

Everything other agents need to know about the processed data. Read data **only** through
`logpulse.data.store`.

## Build, validate, profile

```bash
python scripts/p1_download_data.py                          # raw data (~700 MB, Zenodo + Loghub)
python -m logpulse.data.build --dataset all --source sample # ~15 s
python -m logpulse.data.build --dataset all --source full   # ~2.5 min
python -m logpulse.data.validate                            # all built tables, exit 1 on problems
python -m logpulse.data.profile --dataset all --source full # outputs/{source}/{dataset}/profile.json
python -m logpulse.data.baselines --source full             # outputs/baselines.json (~45 s)
```

Outputs: `data/processed/{source}/{dataset}/{events,templates,metrics,incidents}.parquet` + `split.json`.

## Sizes and time ranges

| Build | Events | Templates | Metric rows | Incidents (train / test) | Time range (UTC) | Train end |
|---|---|---|---|---|---|---|
| bgl / full | 4,747,963 | 525 | 4,019,665 | 9,918 (6,860 / 3,058) | 2005-06-03 22:42 → 2006-01-04 16:00 (214.7 d) | 2005-10-10 18:41 |
| openstack / full | 207,820 | 64 | 11,592 | 4 (4 / 0) | 2017-05-14 19:39 → 2017-05-17 12:02 (2.7 d) | 2017-05-16 10:17 |
| bgl / sample | 69,116 | 214 | 130,000 | 928 (480 / 448) | 2005-11-21 01:13 → 2005-11-27 23:49 (6.9 d) | 2005-11-25 05:11 |
| openstack / sample | 18,434 | 44 | 414 | 4 (0 / 4) | 2017-05-14 19:39 → 21:56 (2.3 h) | 2017-05-14 21:01 |

Components: BGL = 65 values (64 racks `R00`–`R77` + `UNKNOWN`); OpenStack = `nova-api`, `nova-compute`,
`nova-scheduler`. Metric windows: BGL 5 min, OpenStack 1 min, zero-filled for every component.

## What "sample" means

`sample` is a **contiguous slice** of the full data, not the Loghub 2k files (BGL_2k spreads 2,000 lines
over 213 days → empty windows; OpenStack_2k is 15 min with no failed VMs):

* BGL: 2005-11-21 → 2005-11-28 of `BGL.log`. `event_id` / `line_no` are the same as in the full build.
* OpenStack: `openstack_abnormal.log` (contains all 4 failed VMs).

## Rules for using the data

1. **Ground truth is leaky.** `is_alert`, `alert_type`, `alert_count` (`LEAKY_COLUMNS`) and
   `incidents.parquet` are for evaluation and pattern mining on the **train period only**. Never use them in
   detection, trials or prediction.
2. **Learn only from `timestamp < train_end`** (`load_split`). Evaluate on `>= train_end`.
3. **Template ids are numbered per build.** `bgl_T13` in `sample` is not `bgl_T13` in `full`. Never hardcode
   template ids or mix them across sources. `event_id`s *are* stable across builds.
4. **Frames from the store are shared.** Adding/replacing columns is fine; do not modify values in place.
5. Time filters in the store: `start` inclusive, `end` exclusive, UTC (naive = UTC).
6. Categorical dtypes: `component`, `level`, `source`, `template_id`, `template`, … are `category`.
   Compare with strings as usual; use `.astype(str)` before string ops on large frames.

## Known quirks (handled in the parsers)

* **BGL timestamps**: `full_time` in the raw log is US Pacific local time. We use `unix_ts` (UTC) + the
  microseconds from `full_time`.
* **BGL**: 34,470 lines have an empty message (kept, template `""`); 306 lines have location `-` without the
  repeated location field (columns re-aligned, component `UNKNOWN`). 0 lines skipped.
* **OpenStack**: timestamps have no timezone (treated as UTC). Traceback continuation lines have no request
  context; 8 `periodic_task` ERROR lines have an empty message. `CRITICAL` → `FATAL`.
* **OpenStack ids**: `instance_id` appears on `nova-compute` lines only; `request_id` links `nova-api` and
  `nova-compute` (all 4 failed instances can be traced to their API requests this way).
* **OpenStack labels**: only 4 VM instances (100 lines, all `INFO`). Their template set is **identical** to
  normal instances (23 templates): the failure is in timing / latency, not in which messages appear.
  In `full` all 4 are in the train period → use OpenStack for the root-cause demo, not for scoring.
* **BGL incidents** are short bursts: median 12 alert lines over ~20 s. Top types: APPSEV (3,742 incidents),
  KERNMNTF (2,620), KERNTERM (2,035).
* **New templates after `train_end`**: 183 BGL templates first appear in the test period; many are normal
  (e.g. `rbs signal handler` / `total interrupts` statistics, 135k lines each). A new-template detector
  must expect drift.

## Templates

Drain3 (sim 0.5, depth 4) on masked messages (paths, ids, IPs, hex, register dumps, dates, numbers), plus a
split of low-cardinality word slots (`VM Started` vs `VM Stopped`, `spawn` vs `destroy`). Grouping accuracy
vs. Loghub's labelled 2k files: **BGL 0.991, OpenStack 1.000**.

## Baselines (`outputs/baselines.json`) — the "existing methods" row

AIT-style detectors re-implemented on our data and split (BGL full):

| Method | F1 | Note |
|---|---|---|
| New events per event, AIT protocol (random 1 % train) | 0.991 | reproduces the AIT study |
| New events per event, chronological split | **0.202** | precision 0.11: drift after `train_end` |
| Count-vector clustering (1 h per rack, best threshold) | 0.409 | upper bound |
| Count-vector clustering + idf | 0.404 | upper bound |
| Lead time: new-event flag ≤ 60 min before a test incident | 28.4 % of incidents, median 23 min | with 409k flagged non-alert lines |

OpenStack: all template-based baselines F1 ≈ 0 (failed VMs log the same templates as healthy ones).
