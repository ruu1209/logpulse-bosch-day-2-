# The Sentinel, explained

The Sentinel is the first part of LogPulse. It takes the raw BGL log file and turns it into something the
other agents can work with: one clean row per log line, plus an "event id" that says what kind of message
the line is. It is made of four files:

| File | What it does |
|---|---|
| `src/adapters/bgl_adapter.py` | splits one raw BGL line into columns |
| `src/day1/reader_agent.py` | reads the file in chunks, calls the adapter, cleans the messages with regex |
| `src/day1/template_miner.py` | groups cleaned messages into templates with Drain3 |
| `src/day1/semantic_merge.py` | merges templates that mean the same thing (MiniLM + DBSCAN) into events |

All numbers below come from our full run on BGL (`data/processed/run_summary.json` and
`data/processed/templates.json`).

## 1. Reading the file in chunks

BGL.log is about 740 MB and has 4,747,963 lines. Loading it in one go into pandas would need several GB
of RAM, and some of our laptops do not have that. So the reader opens the file once and takes
200,000 lines at a time (`reader.chunk_size` in `config/config.yaml`). For each chunk it:

1. parses the lines with the BGL adapter,
2. cleans the message text with the regex rules below,
3. appends the result to `data/processed/parsed.parquet` with a parquet writer.

So only one chunk is ever in memory. The full file is 24 chunks and the whole step takes about 45 seconds.

Two small things that help:

- The file is opened with `errors="replace"`, so a strange byte turns into a placeholder character instead
  of crashing the run.
- `reader.max_lines` lets us read only the first N lines for a quick test.

On BGL the adapter found 0 broken lines out of 4,747,963. Lines that are too short or have a timestamp we
cannot read are counted as "bad" and skipped, not silently kept.

## 2. The regex cleaning rules

A lot of log messages are the same message with a different number, address or node name in it. For
finding patterns those changing parts are noise, so we replace them with a placeholder. The rules are in
`CLEAN_RULES` in `reader_agent.py` and run in this order. The order matters: node ids have to go first,
otherwise the number rule would eat the digits inside them.

The original message is kept in the `content` column. The cleaned one goes into `clean_content`.

### Rule 1: node ids become `<NODE>`

Pattern: `\bR\d+-M\d+(?:-[A-Z0-9]+)*(?::[A-Z0-9]+(?:-[A-Z0-9]+)*)?`

BGL node names look like `R02-M1-N0-C:J12-U11` (rack, midplane, node card, and so on). Real examples:

```
before: EndServiceAction is restarting the NodeCards in midplane R24-M1 as part of Service Action 282
after:  EndServiceAction is restarting the NodeCards in midplane <NODE> as part of Service Action <NUM>

before: PrepareForService shutting down LinkCard(mLctn(R11-M1-L1), ...
after:  PrepareForService shutting down LinkCard(mLctn(<NODE>), ...
```

The node is not lost: the adapter already saved it in its own `node`, `rack` and `midplane` columns.

### Rule 2: hex values like `0x00544ea8` become `<HEX>`

Pattern: `0x[0-9a-fA-F]+`

```
before: Kernel detected 5044914 integer alignment exceptions (5044907) iar 0x00544ea8, dear 0x01ef66e0 ...
after:  Kernel detected <NUM> integer alignment exceptions (<NUM>) iar <HEX>, dear <HEX> ...
```

### Rule 3: IP addresses (with an optional port) become `<IP>`

Pattern: `\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b`

```
before: ciod: Error reading message prefix on CioStream socket to 172.16.96.116:52391, Link has been severed
after:  ciod: Error reading message prefix on CioStream socket to <IP>, Link has been severed
```

This one runs before the number rule, otherwise `172.16.96.116` would turn into `<NUM>.<NUM>.<NUM>.<NUM>`.

### Rule 4: any number left becomes `<NUM>`

Pattern: `\b\d+(?:\.\d+)?\b`

```
before: generating core.10008
after:  generating core.<NUM>
```

Without this rule every core file number would make a "new" message.

### Rule 5: extra whitespace is collapsed to one space

Pattern: `\s+` replaced with a single space, then the text is trimmed.

```
before: "data   TLB error  interrupt"
after:  "data TLB error interrupt"
```

(This example is made up. We checked about 110,000 distinct real messages and none had double spaces,
because the adapter already splits on whitespace. The rule is a safety net.)

### What the rules do not catch

We want to be honest about two side effects we found while writing this:

- Hex words without `0x` are not cleaned. A real memory dump line `24:1fefff40 25:0000000a 26:1fefff60`
  only becomes `<NUM>:1fefff40 <NUM>:0000000a <NUM>:1fefff60`. That is the
  reason Drain3 makes so many dump templates (see section 5).
- The number rule also hits the digit-only parts of MAC style ids:
  `FF:F2:9F:16:BC:DC` becomes `FF:F2:9F:<NUM>:BC:DC`. It does not hurt detection, it just looks odd.

The tests for every rule are in `tests/test_cleaning.py`.

## 3. Drain3: from messages to templates

After cleaning, the 4,747,963 lines only have 45,876 different messages. Drain3 is a log parser that
builds a small tree from the words of each message and groups messages that share most of their words
into a "template", writing `<*>` where they differ. Two real examples from our catalog:

```
Lustre mount FAILED : bglio828 : point /p/gb1      (1,024 different messages like this)
template: Lustre mount FAILED : <*> : point /p/gb1    (26,426 lines)

iar <NUM> dear 0244c20c                            (18,819 different messages like this)
template: iar <*> dear <*>                            (442,966 lines)
```

The second one shows Drain3 fixing something our regex missed: `0244c20c` is hex without `0x`, so it
survived cleaning, but Drain3 still saw that only that position changes.

Our settings (`template_mining` in the config): tree depth 4, similarity threshold 0.4, max 100 children
per node.

One speed trick: we run Drain3 only on the 45,876 unique messages (most frequent first, so common messages
shape the templates), then map the template id back to all 4.7 million rows with numpy. That takes about
3 seconds instead of minutes.

Result: 1,125 templates. The catalog with line counts and an example per template is saved in
`data/processed/templates.json`.

## 4. MiniLM + DBSCAN: from templates to events

Drain3 only looks at words. Two templates can mean the same thing but use different words or a
different number of fields, and Drain3 will keep them apart. So we do a second pass on meaning:

1. Remove the placeholders (`<NUM>`, `<*>` and so on) from each template so only real words are left.
2. Turn each template into a 384 number vector with the small sentence model `all-MiniLM-L6-v2`.
   Templates with a similar meaning get vectors pointing in a similar direction.
3. Run DBSCAN on those vectors with cosine distance, `eps = 0.15` and `min_samples = 1`. Two templates
   whose distance is under 0.15 end up in the same group. Templates with no close neighbour keep their
   own group.

Each group is an "event". Every row in `parsed.parquet` gets an `event_id`, and the event catalog (line
count, number of templates, severe share, biggest member as its name) is added to `templates.json`.

We kept `eps` small on purpose. With `min_samples = 1` DBSCAN can chain neighbours: A is close to B, B is
close to C, so A and C land together even if they are not close. A bigger `eps` makes that much worse.

## 5. Why 1,125 templates became 336 events

That is a drop of 789, which sounds like a lot, so we checked where it comes from:

- 265 events are still a single template. Nothing was merged there.
- 71 events contain more than one template, 860 templates in total.
- Two of those events alone hold 653 templates:
  - event 82: 352 templates, all memory dump lines like `<NUM>:1feaa7b0 <NUM>:<NUM> <NUM>:000008ce ...`
  - event 228: 301 templates, all floating point register dump lines like `fpr16=<HEX> ffffffff <*> <*>`

So 651 of the 789 "merges" are really just crash dumps being put back together. Drain3 split them up
because the raw hex words (without `0x`) are different on every line, so every dump line looked like a
new template. The other 69 merged events account for the remaining 138.

## 6. The crash dump merge check

A giant group of 352 templates is exactly the kind of thing that could be a DBSCAN chaining mistake, where
unrelated messages get swallowed into one blob. If that happened, real errors would be hidden inside a
"dump" event. So we checked every member template of the two big events against a pattern that only allows
dump-shaped tokens (`<NUM>`, `<HEX>`, `<*>`, 8 digit hex words, `<NUM>:hex` pairs and `fprN=` registers).

Result: 0 of 352 members in event 82 and 0 of 301 members in event 228 were anything other than a dump
line. Both events are also almost fully severe (99.9% and 100% of their lines are at a severe level),
which fits: the machine writes these dumps when a job or the kernel crashes. So we kept both merges.

If you want to repeat the check, load `templates.json`, take `member_template_ids` of events 82 and 228,
and print their `template` text. Every one should look like a row of numbers.

## 7. What comes out

`data/processed/parsed.parquet`, one row per log line, with these columns:

`label, is_alert, timestamp, node, rack, midplane, component, level, content, clean_content, template_id, event_id`

`is_alert` comes from the BGL label column. We only use it to score our detectors, never as an input to
them. Everything after the Sentinel (features, Doctor, Skeptic, Day 2 agents) reads this file and
`templates.json`.
