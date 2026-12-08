# Plugging in a new dataset

LogPulse was built on BGL, but only one file in the whole project knows what a BGL line looks like:
`src/adapters/bgl_adapter.py`. Everything after it works on a table with fixed column names. So to use a
new log source you write one new adapter that produces the same table, point the Reader at it, and the rest
of the pipeline runs as before.

We tried this with the HDFS sample from Loghub. This guide walks through what we did and what we found.

## Step 1: get the data

For HDFS we used the 2,000 line sample from the Loghub repo:

```
mkdir data/raw/hdfs
curl -L -o data/raw/hdfs/HDFS_2k.log https://raw.githubusercontent.com/logpai/loghub/master/HDFS/HDFS_2k.log
```

Everything in `data/raw/` is gitignored, so the file never gets committed. Look at a few lines first:

```
081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating
081109 204005 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.251.73.220:50010 is added to blk_7128370237687728475 size 67108864
```

So an HDFS line is: date (yymmdd), time (hhmmss), process id, level, component followed by `:`, then the
message. All 2,000 lines in the sample follow this shape.

## Step 2: write the adapter

Make `src/adapters/<name>_adapter.py` with one function:

```python
def parse_lines(lines):
    ...
    return df, bad   # a DataFrame and the number of lines we could not read
```

The DataFrame must have exactly these columns, in this order (names come from `src/common/schemas.py`):

| Column | Type | BGL | HDFS (what we chose) |
|---|---|---|---|
| `label` | text | `-` or the alert type | always `-`, see below |
| `is_alert` | bool | `label != "-"` | same rule |
| `timestamp` | datetime, whole seconds | from the unix time field | from date + time |
| `node` | text | `R02-M1-N0-C:J12-U11` | first ip in the message, or `unknown` |
| `rack` | text | `R02` | first two parts of the ip, `10.251` |
| `midplane` | text | `R02-M1` | first three parts of the ip, `10.251.73` |
| `component` | text | `KERNEL`, `APP` ... | `dfs.FSNamesystem`, `dfs.DataNode$DataXceiver` ... |
| `level` | text | `INFO`, `WARNING`, `FATAL` ... | `INFO`, `WARNING` (HDFS writes `WARN`, we rename it) |
| `content` | text | the message | the message |

Things we learned while writing `src/adapters/hdfs_adapter.py`:

- **Use the same level words as BGL.** The Doctor, Skeptic and Forecaster count "severe" lines using
  `SEVERE_LEVELS = ["ERROR", "FATAL", "SEVERE", "FAILURE"]` and the Forecaster also looks for the last
  `FATAL`/`FAILURE` line. If your logs say `WARN` or `CRIT`, map them to these words in the adapter.
- **Labels.** `is_alert` is only used to score our detectors, never as an input. HDFS is labelled per
  block, not per line (the full HDFS_v1 download has an `anomaly_label.csv`). Our adapter takes an optional
  `block_labels` dict and marks every line about an anomalous block as an alert. The 2k sample has no
  label file, so every line is `-`.
- **Node, rack and midplane** are used for spread and blast radius in Day 2. HDFS has no racks, so we use
  the ip address as the node and parts of it as a network group. This is a stand-in, not a real rack, and
  we say so in the code. 709 of the 2,000 lines have no ip at all and get `unknown`.
- **Count bad lines, do not crash.** A line that does not match, or a time that cannot be read, is skipped
  and counted in `bad`. The Reader adds these up and prints them.
- **Make sure a batch with no good node ids still works.** While testing we found that the BGL adapter
  crashes if *no* line in a batch has a dash in its node id (see the `xfail` test in
  `tests/test_adapter_edge_cases.py`). It never happens on real BGL chunks, but we avoided the same
  pattern in the HDFS adapter.

## Step 3: test it

Copy the pattern from the bottom of `tests/test_adapter_edge_cases.py`:

- a few real lines written into the test, checking each column,
- one test that compares the column names and the timestamp type with the BGL adapter,
- one test on the real sample file that is skipped when the file is not downloaded.

```
python -m pytest tests/test_adapter_edge_cases.py -q
```

## Step 4: point the Reader at the new adapter

Right now the Reader imports the BGL adapter directly, on one line in `src/day1/reader_agent.py`:

```python
from src.adapters.bgl_adapter import parse_lines
```

To run on HDFS, change that line to `from src.adapters.hdfs_adapter import parse_lines` and set
`paths.raw_log` in `config/config.yaml` to `data/raw/hdfs/HDFS_2k.log`.

Two warnings:

- Do this locally and do not commit it, the team version runs on BGL.
- A normal run overwrites `data/processed/`, which holds the BGL results. Use test mode so the outputs go
  to `data/processed_test/` instead. Set the number higher than the file length so every line is read:

```
# PowerShell
$env:LOGPULSE_TEST_LINES = "100000000"; python -m src.day1.run_day1
# Git Bash
LOGPULSE_TEST_LINES=100000000 python -m src.day1.run_day1
```

(A nicer way would be an `adapter:` setting in the config. We left it as a one line change because only
the Reader needs it.)

## Step 5: check the cleaning rules

The regex rules in `reader_agent.py` were written for BGL (see `docs/sentinel_explained.md`). On HDFS one
of them only half works: HDFS block ids look like `blk_38865049064139660` or `blk_-6952295868487656571`.
The number rule needs a word boundary before the digits, so it masks the negative ids (`blk_-<NUM>`) but
leaves the positive ones untouched, because `_` and `3` are both word characters.

What that does on the 2k sample:

| | unique cleaned messages | Drain3 templates |
|---|---|---|
| BGL rules only | 1,131 | 17 |
| plus a rule `blk_-?\d+` -> `<BLK>` (tried in memory) | 192 | 16 |
| Loghub's hand labelled answer | | 14 |

So for a new dataset it is worth adding a rule for its own ids, placed before the number rule. The two
templates still left over are `BLOCK* ask <IP> to delete <BLK> <BLK> ...` lines with a different number of
blocks. Drain3 keeps lines with a different word count apart, which is expected.

## What happened when we ran Day 1 on HDFS

We ran every Day 1 step on HDFS_2k with the HDFS adapter swapped in (outputs written to a temp folder, not
to `data/processed`). Every step finished without an error:

| Step | Result |
|---|---|
| Reader | 2,000 lines read, 0 bad, 9 Nov 2008 20:36 to 11 Nov 2008 10:20 |
| Drain3 | 1,131 unique messages, 17 templates |
| MiniLM + DBSCAN | 16 events (the two "ask to delete" templates merged) |
| EDA | 203 nodes, 6 components, 1,920 INFO and 80 WARNING lines |
| Features | 454 five minute windows, 305 with logs |
| Doctor | 14 windows flagged, 7 candidates |
| Skeptic | 0 confirmed, 1 downgraded, 6 rejected |
| Validation | all scores 0, because there are no labels |

Our honest reading: this proves the plumbing works on a second format, and nothing more. The sample is too
small to say anything about detection. It covers 38 hours, has no labels, and has no ERROR or FATAL lines,
so the severe-line features are always 0 and the Skeptic's severe rule can never fire. The "100% of false
alarms removed" line in the validation output means nothing here, since every candidate counts as false
when there are no incidents at all.

To really test detection on HDFS you would need the full HDFS_v1 set (about 11 million lines) with its
`anomaly_label.csv`, passed in through `block_labels`.

## What else is BGL specific

If you go further than Day 1, these are the places that assume BGL-like data:

- `src/day2/incidents.py` builds incidents from the alert labels. No labels means no incidents, and then
  the Detective, Forecaster and Recommender have nothing to learn from.
- `config/playbook.yaml` is written for BGL alert types (KERNDTLB, APPSEV and so on). A new system needs
  its own playbook entries.
- The Doctor's baseline is the previous 288 active windows (about one day of logs). A dataset shorter than
  that, like HDFS_2k, never builds a full baseline.

## Checklist

1. Raw file in `data/raw/<name>/`, not committed.
2. `src/adapters/<name>_adapter.py` returns the 9 columns in order, with BGL level words.
3. Tests for the adapter, including one on the real file that skips when it is missing.
4. One line import change in the Reader, `raw_log` in the config, run in test mode.
5. Check the cleaning: compare unique cleaned messages and template counts, add rules for the new ids.
6. Read the numbers with the dataset's limits in mind (labels, severe levels, length).
