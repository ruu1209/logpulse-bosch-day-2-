# LogPulse Day 1 summary (full file, 4,747,963 lines)

## Dataset explored

BGL (BlueGene/L supercomputer logs, Loghub), full file, 4,747,963 lines: 4,747,953 lines parsed, 10 quarantined, 306 repaired (missing type field). Time span 2005-06-03 15:42 to 2006-01-04 08:00 (214.68 days), 69,252 distinct nodes. The first 60% of the time range (until 2005-10-10 11:05) is training, the last 40% is test.

## Key patterns

- Severity is skewed: FATAL 855,501 lines vs INFO 3,735,813. 507,103 of 855,501 FATAL lines are labelled normal, so a FATAL level alone does not mean an alert.
- Alerts: 348,460 alert lines vs 4,399,493 normal; categories KERNDTLB 152,734, KERNSTOR 63,491, APPSEV 49,651, KERNMNTF 31,531, KERNTERM 23,338, KERNREC 6,145, APPREAD 5,983, KERNRTSP 3,983, APPRES 2,370, APPUNAV 2,048, APPTO 1,991, KERNMICRO 1,503, APPOUT 816, KERNMNT 720, APPBUSY 512, KERNMC 342, APPCHILD 320, KERNSOCK 209, KERNPOW 192, LINKIAP 166, APPALLOC 144, KERNSERV 94, MASABNORM 37, LINKDISC 24, KERNPAN 18, KERNCON 16, KERNNOETH 14, LINKPAP 14, MONPOW 12, APPTORUS 10, MASNORM 10, KERNPROG 5, KERNFLOAT 3, KERNRTSA 3, MMCS 3, LINKBLL 2, MONNULL 2, KERNBIT 1, KERNEXT 1, KERNTLBE 1, MONILL 1.
- Bursty traffic: 47,335 of 61,829 five-minute windows are empty.
- Drain3 reduces 4,747,953 lines to 808 templates (5876.2 lines per template). Most frequent: `generating core.<NUM>` (1,706,751); `iar <*> dear <*>` (442,966); `<NUM> double-hummer alignment exceptions` (295,764).
- Nodes with most FATAL/ERROR/SEVERE/FAILURE lines: R30-M0-N9-C:J16-U01 (152,229), NULL (88,802), UNKNOWN_LOCATION (6,367), R71-M0-N4-C:J14-U01 (1,567), R12-M0-N0-C:J12-U01 (1,385).

## Top confirmed anomalies

The detectors flagged 1803 windows; the Skeptic returned CONFIRM 788, WATCH 1002, REJECT 13. Back-to-back windows are grouped into incidents and the strongest window of each is shown.

**1. 2005-09-20 12:05:00 to 2005-09-20 12:10:00** (train, incident 2005-09-20 12:05:00 to 2005-09-20 12:20:00 (3 windows)): 42,272 error-like lines vs a 24 h baseline median of 0.0; z = 42272.0, Isolation Forest score 0.839. Top nodes: NULL (42271), UNKNOWN_LOCATION (1).

Checks: a) PASS: both detectors flagged this window; b) FAIL: 1 consecutive flagged window(s) up to and including this one; c) PASS: error rate 100.0% vs 24h baseline 51.5% (rose); d) PASS: 42272 error-like lines, 0 FATAL

```
L-03431639  - 1127243377 2005.09.20 UNKNOWN_LOCATION 2005-09-20-12.09.37.436302 UNKNOWN_LOCATION NULL DISCOVERY SEVERE While initializing service card iDo with LP of FF:F2:9F:15:1F:49:00:0D:60:EA:E0:B
L-03395426  - 1127243158 2005.09.20 NULL 2005-09-20-12.05.58.880002 NULL RAS MMCS ERROR idoproxydb hit ASSERT condition: ASSERT expression=0 Source file=idotransportmgr.cpp Source line=1043 Function=i
L-03412620  - 1127243221 2005.09.20 NULL 2005-09-20-12.07.01.639627 NULL RAS MMCS ERROR Ido packet timeout
```

**2. 2005-06-14 10:45:00 to 2005-06-14 10:50:00** (train, incident 2005-06-14 10:15:00 to 2005-06-14 11:35:00 (16 windows)): 17,770 error-like lines vs a 24 h baseline median of 0.0; z = 17770.0, Isolation Forest score 0.848. Top nodes: R26-M0-N1-C:J02-U01 (5), R26-M0-N1-C:J02-U11 (5), R26-M0-N1-C:J03-U01 (5).

Checks: a) PASS: both detectors flagged this window; b) PASS: 7 consecutive flagged window(s) up to and including this one; c) FAIL: error rate 100.0% vs 24h baseline 93.8% (volume, not rate); d) PASS: 17770 error-like lines, 17770 FATAL

```
L-00627121  - 1118771100 2005.06.14 R27-M0-N0-C:J13-U01 2005-06-14-10.45.00.008819 R27-M0-N0-C:J13-U01 RAS KERNEL FATAL machine check enable..............0
L-00627122  - 1118771100 2005.06.14 R21-M0-N7-C:J03-U01 2005-06-14-10.45.00.014327 R21-M0-N7-C:J03-U01 RAS KERNEL FATAL auxiliary processor.........................0
L-00627695  - 1118771110 2005.06.14 R26-M0-NB-C:J09-U11 2005-06-14-10.45.10.515832 R26-M0-NB-C:J09-U11 RAS KERNEL FATAL floating pt ex mode 0 enable......0
```

**3. 2005-06-14 09:50:00 to 2005-06-14 09:55:00** (train, incident 2005-06-14 09:30:00 to 2005-06-14 10:05:00 (7 windows)): 17,193 error-like lines vs a 24 h baseline median of 0.0; z = 17193.0, Isolation Forest score 0.837. Top nodes: R20-M0-N0-C:J02-U01 (2), R20-M0-N0-C:J02-U11 (2), R20-M0-N0-C:J03-U01 (2).

Checks: a) PASS: both detectors flagged this window; b) PASS: 5 consecutive flagged window(s) up to and including this one; c) FAIL: error rate 100.0% vs 24h baseline 86.1% (volume, not rate); d) PASS: 17193 error-like lines, 17193 FATAL

```
L-00489589  KERNSTOR 1118767800 2005.06.14 R12-M0-NF-C:J04-U11 2005-06-14-09.50.00.015300 R12-M0-NF-C:J04-U11 RAS KERNEL FATAL data storage interrupt
L-00499667  - 1118767996 2005.06.14 R25-M0-N3-C:J09-U11 2005-06-14-09.53.16.412228 R25-M0-N3-C:J09-U11 RAS KERNEL FATAL instruction address: 0x00004ed8
L-00489590  KERNSTOR 1118767800 2005.06.14 R12-M0-NF-C:J02-U01 2005-06-14-09.50.00.042056 R12-M0-NF-C:J02-U01 RAS KERNEL FATAL data storage interrupt
```

**4. 2005-08-03 16:10:00 to 2005-08-03 16:15:00** (train, incident 2005-08-03 16:05:00 to 2005-08-03 16:20:00 (3 windows)): 14,912 error-like lines vs a 24 h baseline median of 0.0; z = 14912.0, Isolation Forest score 0.838. Top nodes: NULL (14906), UNKNOWN_LOCATION (6).

Checks: a) PASS: both detectors flagged this window; b) PASS: 2 consecutive flagged window(s) up to and including this one; c) PASS: error rate 100.0% vs 24h baseline 44.5% (rose); d) PASS: 14912 error-like lines, 0 FATAL

```
L-02945425  - 1123110782 2005.08.03 UNKNOWN_LOCATION 2005-08-03-16.13.02.816854 UNKNOWN_LOCATION NULL DISCOVERY SEVERE While initializing service card iDo with LP of FF:F2:9F:15:1F:4A:00:0D:60:EA:E0:B
L-02936311  - 1123110600 2005.08.03 NULL 2005-08-03-16.10.00.014841 NULL RAS MMCS ERROR idoproxydb hit ASSERT condition: ASSERT expression=0 Source file=idotransportmgr.cpp Source line=1043 Function=i
L-02936334  - 1123110600 2005.08.03 NULL 2005-08-03-16.10.00.354411 NULL RAS MMCS ERROR Ido packet timeout
```

**5. 2005-06-13 17:45:00 to 2005-06-13 17:50:00** (train, incident 2005-06-13 17:35:00 to 2005-06-13 17:55:00 (4 windows)): 9,650 error-like lines vs a 24 h baseline median of 0.0; z = 9650.0, Isolation Forest score 0.822. Top nodes: R00-M0-N1-C:J02-U01 (1), R00-M0-N1-C:J02-U11 (1), R00-M0-N1-C:J03-U01 (1).

Checks: a) PASS: both detectors flagged this window; b) PASS: 3 consecutive flagged window(s) up to and including this one; c) FAIL: error rate 100.0% vs 24h baseline 74.0% (volume, not rate); d) PASS: 9650 error-like lines, 9650 FATAL

```
L-00399354  - 1118709900 2005.06.13 R10-M0-N5-C:J05-U11 2005-06-13-17.45.00.033721 R10-M0-N5-C:J05-U11 RAS KERNEL FATAL instruction address: 0x00004ed8
L-00399355  - 1118709900 2005.06.13 R10-M0-N5-C:J03-U11 2005-06-13-17.45.00.060678 R10-M0-N5-C:J03-U11 RAS KERNEL FATAL instruction address: 0x00004ed8
L-00399356  - 1118709900 2005.06.13 R10-M0-N5-C:J07-U11 2005-06-13-17.45.00.087972 R10-M0-N5-C:J07-U11 RAS KERNEL FATAL instruction address: 0x00004ed8
```

## Early signals (training period only)

343 alert episodes in training. For each template we compare how often it appears in normal lines during the 60 minutes before an episode vs the rest of training (minimum 20 occurrences).

**Highest ratio**

| Template | Ratio | Before | Elsewhere | Episodes preceded |
|---|---|---|---|---|
| `ciod: Unexpected eof at line <NUM> of node map file <*>` | x62.2 | 256 | 32 | 1/343 |
| `ciod: Error loading <*> invalid or missing program image, <*> <*> <*>` | x34.1 | 17,008 | 3,992 | 2/343 |
| `LinkCard is not fully functional` | x10.0 | 131 | 104 | 3/343 |
| `While initializing <*> card iDo machine with LP of <*> caught java.io.IOExceptio` | x8.9 | 272 | 245 | 2/343 |
| `LinkCard power module U58 is not accessible` | x8.7 | 156 | 142 | 3/343 |

**Precede the most episodes (ratio >= 2.0)**

| Template | Ratio | Before | Elsewhere | Episodes preceded |
|---|---|---|---|---|
| `suppressing further interrupts of same type` | x2.5 | 684 | 2,215 | 36/343 |
| `critical input interrupt (unit=<HEX> bit=<HEX>): warning for <*> <*> wire` | x2.6 | 706 | 2,194 | 34/343 |
| `Node card VPD check: <*> node in processor card slot <*> do not match. VPD ecid ` | x2.4 | 4,634 | 15,300 | 27/343 |
| `EndServiceAction <NUM> performed upon <*> by <*>` | x4.9 | 65 | 105 | 20/343 |
| `EndServiceAction is restarting the <*> in midplane <*> as part of Service Action` | x3.4 | 135 | 321 | 20/343 |

The top-10 templates by ratio each precede at most 3 of 343 episodes, so a high ratio often reflects one episode rather than a general warning. The coverage ranking shows which templates recur before many episodes.

## How well it works (test period)

Test period: 85.87 days, 317 of 24,731 windows (1.3%) contain alert lines.

| Detector | Precision | Recall | F1 | False alarms/day |
|---|---|---|---|---|
| z-score alone | 0.526 | 0.83 | 0.644 | 2.76 |
| Isolation Forest alone | 0.734 | 0.435 | 0.547 | 0.58 |
| either detector (before Skeptic) | 0.51 | 0.83 | 0.631 | 2.95 |
| Skeptic CONFIRM | 0.664 | 0.524 | 0.586 | 0.98 |
| Skeptic CONFIRM or WATCH | 0.517 | 0.83 | 0.637 | 2.86 |

The Skeptic changes false alarms per day from 2.95 to 0.98 and recall from 0.83 to 0.524.
Early warning: 17 of 189 test episodes had a CONFIRM or WATCH alarm in the 60 minutes before they started (median lead 35.3 min). At a random time the chance of such an alarm is 14.7%. That is not better than chance: the detectors react during episodes (165 of 189 had an alarm during the episode) rather than before them, so they do not yet give early warning.

## What to investigate on Day 2

- Correlation across nodes: CONFIRM windows name 684 distinct nodes in their top-3 lists; most frequent R00-M0-N0-I:J18-U01 (128), R00-M0-N0-I:J18-U11 (126), R00-M0-N4-I:J18-U01 (112), R30-M0-N9-C:J16-U01 (78), R02-M1-N1 (34). Check whether failures spread within a rack/midplane (R..-M..) and in what order.
- Prediction: use counts of the early-signal templates in the trailing hour as features (e.g. `suppressing further interrupts of same type`: x2.5, before 36 of 343 training episodes) and test whether they beat the chance rate.

## Agent run

- **sentinel**: ok in 39.19 s
- **pathologist**: ok in 7.36 s
- **router**: ok in 0.0 s
- **findings_detailed**: ok in 0.04 s
