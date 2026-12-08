# LogPulse

LogPulse is our project for the Bosch AI Innovation Hackathon. It reads the log of the Blue Gene/L supercomputer (the BGL dataset from Loghub), finds unusual periods, checks them before raising an alert, explains what happened, predicts whether a new incident will start in the next 30 or 60 minutes, and suggests what to do. A small set of agents does this work. Each one is a plain Python module, and a LangGraph flow runs them in order.

## The problem

On call engineers drown in alerts. BGL alone has 4,747,963 log lines over 214 days (2005-06-03 to 2006-01-04), and 348,460 of them are labelled as alert lines. Nobody can read that. Most alerting tools fire when something is already broken, and many of the alerts they send are noise, so engineers learn to ignore them.

## What we want to give the engineer

- Less noise. We turn millions of lines into a short list of anomalies, and a separate agent (the Skeptic) throws out the ones that look like noise before anyone sees them.
- A warning before the incident, not during it (the hardest part; see Results for how far we got). The Forecaster gives a High / Medium / Low risk for "a new incident starts within 60 minutes", tuned to an alert budget (for example 3 warnings a day), so the engineer decides how many warnings they are willing to get.
- A next step. Every warning comes with where to look (rack and midplane), the reasons, and ranked actions from a playbook.
- Proof. Every answer points to evidence IDs (`INC-0042`, `ANOM-0137`, `PRED-2005-11-14T10:35`, `REC-INC-0042-1`), and every anomaly keeps sample log lines, so an engineer can check it.
- Data can stay on premise. The whole pipeline runs on one laptop. The Advisor uses a local LLM through Ollama by default. Cloud LLMs are optional and only used if you put a key in `.env`. Plant, test bench or vehicle logs often cannot leave the site, so this matters for a company like Bosch.

## Headline numbers

LogPulse is a working end to end system with honest evaluation. It cuts alert noise well and explains every claim with evidence. Warning BEFORE an incident starts is hard on this data: we get a real but small gain over chance, and we show exactly how small.

| | Number | How we measure it |
|---|---|---|
| Alert reduction | 4,747,963 lines -> 680 confirmed anomalies | one confirmed anomaly for every 6,982 raw lines (whole log) |
| Incidents caught | 94% (Doctor alone), 87% after the Skeptic | TEST range, 89 incidents, share with at least one anomaly while the incident was happening |
| False alarms | 1.49 -> 0.65 a day | TEST range, Doctor alone vs confirmed by the Skeptic (56% fewer, at 75% incident recall) |
| Early warning | 18 of 89 test incidents (1 in 5) vs about 11 (1 in 8) for random alarms | warning within 60 minutes before onset, at 3 alerts a day; 12% of our alerts are followed by an incident, 9% of random ones |
| Evidence | every Advisor answer cites IDs; an LLM answer that mentions an ID it was not given is thrown away | `citation_problem()` in `src/day2/advisor_agent.py`, tested in `tests/test_advisor.py` |

The TEST range is the last 20% of the time range (2005-11-22 17:20 to 2006-01-04 16:00). Day 2 never tunes anything on it. Day 1 settings were chosen while looking at the whole log, so the Day 1 TEST numbers are not fully blind (see Limitations).

## How it works

```mermaid
flowchart LR
    raw[("data/raw/BGL.log<br/>4.7 million lines")]
    labels[("BGL labels<br/>grading, and Forecaster<br/>training on TRAIN only")]

    subgraph day1["Day 1: what is unusual right now"]
        reader["Reader<br/>regex + Drain3 + MiniLM/DBSCAN"]
        feats["5 minute window features"]
        doctor["Doctor<br/>robust z score + Isolation Forest"]
        skeptic["Skeptic<br/>4 rule checks"]
        reader --> feats
        feats --> doctor
        doctor --> skeptic
    end

    subgraph day2["Day 2: explain, warn early, advise"]
        incidents["Incidents<br/>built from the labels"]
        detective["Detective<br/>timeline, spread path,<br/>blast radius, root cause candidate"]
        forecaster["Forecaster<br/>gradient boosted trees<br/>risk in the next 30 / 60 min"]
        recommender["Recommender<br/>playbook + past incident stats"]
        advisor["Advisor<br/>local LLM or rules<br/>cites evidence IDs"]
    end

    orch{{"Orchestrator<br/>LangGraph StateGraph<br/>batch and replay modes"}}
    ui["Streamlit dashboard<br/>7 pages, ends in the Time Machine"]

    raw --> reader
    skeptic --> detective
    feats --> forecaster
    detective -->|"precursor events"| forecaster
    detective --> recommender
    forecaster --> recommender
    detective --> advisor
    forecaster --> advisor
    recommender --> advisor
    labels -.-> incidents
    incidents -.-> detective
    incidents -.-> forecaster
    orch -.-> day2
    skeptic --> ui
    advisor --> ui
```

Dotted arrows carry the labels. The labels grade every agent. Only two things learn from them, and only on the TRAIN range: the Detective's precursor mining and the Forecaster.

### The agents

| Agent | What it does | Technique | Kind |
|---|---|---|---|
| Reader | Parses every line, masks numbers and IDs, groups lines into templates, merges templates that mean the same thing into events | regex cleaning, Drain3 templates, MiniLM sentence embeddings + DBSCAN | rules + pretrained embedding model |
| Doctor | Flags unusual 5 minute windows | rolling robust z score against the last 288 windows that had logs, plus an Isolation Forest on 10 window features | statistics + unsupervised ML |
| Skeptic | Checks every flagged anomaly and marks it confirmed, downgraded or rejected | four checks: persistence, detector agreement, daily rhythm, noise | rules |
| Detective | Explains an incident or anomaly: event timeline, how it spread over rack -> midplane -> node card -> node, blast radius, root cause candidate, evidence graph | precursor lift mined on the TRAIN range, networkx graph | statistics + graph |
| Forecaster | Predicts whether a NEW incident starts within 30 or 60 minutes and gives High / Medium / Low risk at an alert budget, with 3 reasons | HistGradientBoostingClassifier on past only window features, trained on TRAIN labels, calibrated on the validation range, strict 60/20/20 time split | supervised ML |
| Recommender | Ranks up to 3 actions per prediction, anomaly or incident, with confidence, urgency and expected recovery time | hand written playbook (`config/playbook.yaml`) + statistics learned from TRAIN incidents | rules + statistics |
| Advisor | Answers questions in plain English and cites the evidence IDs it used | local Ollama LLM by default (`llama3.2:3b`), Anthropic or OpenAI optional, rule based fallback when no LLM is reachable | LLM + rules |
| Orchestrator | Runs the agents in order (batch mode) and prepares the slices the Time Machine steps through (replay mode) | LangGraph StateGraph | workflow |

"Root cause candidate" is on purpose. The Detective finds the earliest unusual event with a high lift before the onset. That is a statistical link, not proof of cause.

BGL has no CPU, memory or response time metrics. We use what the log gives us as proxies: error rate, new event types, the severity mix, and how many midplanes are involved.

### The dashboard

| Page | What you see |
|---|---|
| Home | the business summary, the headline numbers and what each agent did |
| 1 Explore | the dataset, how a raw line becomes a template and an event, daily volume and error rate |
| 2 Anomalies | every anomaly the Doctor flagged and the Skeptic's verdict, with the log lines behind it |
| 3 Incidents | real incidents with the Detective's timeline, root cause candidate, spread path, blast radius and the Recommender's actions |
| 4 Risk | the forecast against two simple rules and random alarms, an alert budget slider that re-grades the saved forecasts (it matches `forecast_eval.json` exactly), and the risk over time |
| 5 Ask Advisor | ask a question in plain English, get an answer with evidence IDs, and see the made up ID guard reject a sample answer |
| 6 Time Machine | pick a past TEST incident, rewind to minutes before onset and step forward. You see the risk, the signals, the recommendations and the Advisor's warning at that moment, then the real onset and the lead time we would have had |

## How to run

### 1. Get the data

BGL comes from Loghub. Each line starts with a label: `-` means normal, anything else is an alert type set by experts.

```powershell
mkdir data\raw
curl.exe -L -o data\raw\BGL.zip "https://zenodo.org/records/8196385/files/BGL.zip?download=1"
tar -xf data\raw\BGL.zip -C data\raw
```

This gives `data/raw/BGL.log` (4,747,963 lines, about 743 MB). It is in `.gitignore` and is never committed.

### 2. Install (Python 3.12, Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
$env:PIP_CONSTRAINT = "$PWD\build-constraints.txt"
python -m pip install -r requirements.txt
$env:PIP_CONSTRAINT = $null
```

drain3 0.9.11 is only published as source code, and with a recent setuptools it builds an empty package. `build-constraints.txt` makes pip build it with an older setuptools. If `import drain3` still fails, run `python -m pip cache remove drain3` and install again.

The first Day 1 run downloads the MiniLM model (`all-MiniLM-L6-v2`, about 90 MB) from Hugging Face. After that everything runs offline, except a cloud LLM if you choose one.

### 3. Run the pipeline and the dashboard

```powershell
python -m src.day1.run_day1     # Day 1: Reader, Doctor, Skeptic, findings, validation
python -m src.day2.run_day2     # Day 2: incidents, Detective, Forecaster, Recommender, replay index
streamlit run app/Home.py       # dashboard at http://localhost:8501
```

All outputs go to `data/processed/`. The Day 1 steps took about 73 seconds in our last full run (see `run_summary.json`), not counting the model download.

### 4. Optional: a local LLM for the Advisor

Install Ollama from https://ollama.com, then:

```powershell
ollama pull llama3.2:3b
copy .env.example .env          # only if you want to change the provider or add a cloud key
```

Ollama listens on `http://localhost:11434`. With `LOGPULSE_LLM_PROVIDER=auto` the Advisor tries Ollama first, then Anthropic or OpenAI if a key is set, then rule based answers. So the Ask Advisor page works with no LLM at all, just with plainer answers. Never commit `.env`.

### Test mode

To check that everything runs end to end in a few seconds, read only the first 100,000 lines:

```powershell
$env:LOGPULSE_TEST_LINES = "100000"
python -m src.day1.run_day1
python -m src.day2.run_day2
streamlit run app/Home.py
Remove-Item Env:LOGPULSE_TEST_LINES
```

In Git Bash: `LOGPULSE_TEST_LINES=100000 python -m src.day1.run_day1`. Test mode writes to `data/processed_test/`, so it never overwrites the full results, and the dashboard reads from there while the variable is set. The numbers from a test run mean nothing: 100,000 lines cover only the first days of the log.

### With Docker

The image holds the dashboard code only. It never runs Day 1 (no torch, no MiniLM, no drain3 inside) and holds no data. Run the pipeline on your machine first; `docker-compose.yml` then mounts `data/processed` into the container read only.

```powershell
docker compose up --build                            # dashboard at http://localhost:8501
```

With a local LLM in a second container:

```powershell
docker compose --profile llm up -d --build           # dashboard + Ollama, in the background
docker compose exec ollama ollama pull llama3.2:3b   # once; the model stays in a Docker volume
docker compose --profile llm down                    # stop both
```

Inside Docker the Advisor talks to `http://ollama:11434`. If Ollama already runs on your host, stop it first (port 11434), or point `OLLAMA_URL` in `docker-compose.yml` at `http://host.docker.internal:11434` and skip the `llm` profile. `.env` is optional; if it exists, its keys are passed to the container. The image installs `requirements-app.txt`, which pins numpy, scikit-learn and joblib to the versions that saved the Forecaster model.

<!-- Remove the next line once docker compose up has been tested on a real Docker install. -->
We wrote the Docker files without Docker on our laptop, so they have not been built and tested yet.

## Results

### Day 1: detection (scored against the BGL labels)

The Doctor flags 3.4% of all 5 minute windows (2,124 of 61,841). The first 24 hours are a warm-up with no baseline, so they are never flagged or scored. After the warm-up the labels give 523 real incidents (alert windows less than 60 minutes apart form one incident).

Whole log:

| Stage | Anomalies | False alarms | Precision per anomaly | Incidents caught |
|---|---|---|---|---|
| Doctor, everything flagged | 1,032 | 338 | 0.672 | 0.952 |
| Skeptic: confirmed + downgraded | 867 | 264 | 0.696 | 0.857 |
| Skeptic: confirmed only | 680 | 186 | 0.726 | 0.751 |

TEST range only (from 2005-11-22 17:20, 89 incidents, 2.2% of windows flagged):

| Stage | Anomalies | False alarms | Precision per anomaly | Incidents caught |
|---|---|---|---|---|
| Doctor, everything flagged | 166 | 64 | 0.614 | 0.944 |
| Skeptic: confirmed + downgraded | 134 | 45 | 0.664 | 0.865 |
| Skeptic: confirmed only | 104 | 28 | 0.731 | 0.753 |

Precision per anomaly is the share of our anomalies that overlap a labelled alert. "Incidents caught" is the share of real incidents with at least one of our anomalies while the incident was happening. The Skeptic removes 45% of the Doctor's false alarms on the whole log (338 -> 186 for confirmed only), and we lose about 20 points of incident recall for it. All numbers come from `data/processed/validation.json`.

Catching an incident while it happens is the easy part on BGL (see Limitations). The useful part is the warning before onset, which is Day 2.

### Day 2: incidents and the forecast

The labels give 525 incidents in total (523 above plus 2 in the warm-up day). The time split puts 337 in TRAIN (to 2005-10-10 18:40), 99 in validation (to 2005-11-22 17:20) and 89 in TEST (to 2006-01-04 16:00).

**The forecast, TEST range, 60 minutes ahead** (from `forecast_eval.json`). A warning counts if an alert fires in the 60 minutes before an incident starts. Each method gets the same alert budget; its threshold is chosen on the validation range. After an alert, the next 60 minutes stay quiet (one page, not twelve).

| Alerts a day | Method | Incidents warned (of 89) | Median lead | False alarms a day | Alerts followed by an incident |
|---|---|---|---|---|---|
| 1 | Our forecast | 4 (4%) | 26 min | 1.05 | 8% |
| 1 | Random alarm, 30 runs | 2.8 (3%), range 0 to 7 | 30 min | 0.64 | 9% |
| 3 | **Our forecast** | **18 (20%)** | 28 min | 3.07 | **12%** |
| 3 | Severe lines in the last 30 min | 1 (1%) | 36 min | 1.23 | 2% |
| 3 | An incident in the last 6 hours | 3 (3%) | 50 min | 2.56 | 3% |
| 3 | Random alarm, 30 runs | 10.6 (12%), range 7 to 14 | 31 min | 2.55 | 9% |
| 5 | Our forecast | 25 (28%) | 33 min | 4.89 | 11% |
| 5 | An incident in the last 6 hours | 21 (24%) | 34 min | 4.03 | 11% |
| 5 | Random alarm, 30 runs | 17.5 (20%), range 10 to 23 | 31 min | 4.38 | 9% |

What this means, plainly:

- At 3 alerts a day the forecast warns 1 in 5 test incidents, against about 1 in 8 for alarms at random moments. 18 is above every one of the 30 random runs (at most 14). A real gain, but a small one.
- At 5 alerts a day the simple rule "an incident happened in the last 6 hours" is about as good (21 against 25, within noise, and 11% of its alerts are right, the same as ours), and on the validation range it was better than our model. Over all windows the ranking score is weak too: PR AUC 0.092 for the forecast, 0.094 for that rule, base rate 0.088.
- The median lead time (28 minutes) is not evidence of skill: a random alarm that lands in the hour before an onset also gets about 30 minutes.
- For 11 of the 18 warned incidents, the top reason given for the alert is the time of day. Application incidents cluster in the afternoon and evening, and the model learned that pattern; it is not an early sign in the log.
- The "severe lines" rule cannot even spend its budget (it fires about 1.2 times a day), so it is a weak competitor.
- Per category (3 alerts a day): application / job 13 of 65 warned, kernel / compute node 3 of 22 (none of the 6 KERNMC incidents), the two one-incident categories 1 of 1 each. The only KERNDTLB test incident was missed.
- 30 minutes ahead is worse: 9 of 89 warned at 3 alerts a day (random about 5), with a median lead of 5 minutes.

**Time Machine examples** (both TEST range, checked with the real replay):

- INC-0440, 2005-11-23 03:31. The alert fires at 03:15 on midplane R62-M0, where the incident starts: 16.5 minutes of warning. Reasons include a learned precursor ("debugger died" lines), and the Detective's root cause candidate is that same event, 18 minutes before onset. The cleanest of the 18 warned incidents.
- INC-0478, 2005-12-04 18:31, a kernel incident with 1,036 alert lines. Risk stays Low for the whole hour before it (highest 0.097, alert threshold 0.105). No warning. Most test incidents look like this.

**Detective and Recommender.** A root cause candidate is found for 97% of incidents, but for 83% it is the first alert line itself (only 17% come before the onset), so on BGL it mostly re-describes the incident. The Recommender writes actions for every incident and kept anomaly, and preventive actions only where an alert really fires (278 alerts, 555 actions). 68% of the preventive actions come from the generic playbook rule, because most warnings carry only numbers and no event text that matches a specific rule.

## Limitations

- Severity overlaps the labels. Every BGL alert line is FATAL (348,398) or FAILURE (62). Our severity features partly measure the labels themselves, so catching an incident while it happens is not a strong result on this dataset. What matters is the warning before onset, and that is what the Forecaster and the Time Machine measure.
- Distribution shift. TRAIN incidents are 76% kernel / compute node, TEST incidents are 73% application / job. The validation range, where we calibrate and pick thresholds, is 82% kernel. So the Forecaster learns and is tuned mostly on kernel incidents and is tested mostly on application ones. We report results per category.
- No resource metrics. BGL has no CPU, memory or response times. We use error rate, new event types and severity mix as proxies.
- Day 1 settings were chosen while looking at scores on the whole log, which includes the TEST range (see `docs/OVERNIGHT_LOG.md`). So even the TEST range Day 1 numbers are not a fully blind test. Day 2 thresholds are set on the validation range only.
- The labels are only used to grade, with two exceptions, both on the TRAIN range only: the Forecaster trains on them and the Detective mines precursor events with them.
- The playbook is hand written by us. We are not BGL operators, and we have no record of what the real operators did, so the recommendations are reasonable first steps, not proven fixes. Expected recovery times come from how long labelled incidents lasted, not from repair records.
- The root cause is a candidate: the earliest unusual event with high lift before the onset. It can be a symptom of the real cause.
- The TEST range has 89 incidents, so every TEST number has a wide margin of error.
- "Incident" is our definition (alert windows less than 60 minutes apart). A different gap gives different counts.
- The Advisor's default model is a small 3B model. It only sees the evidence we pass it and must cite IDs, but it can still misread. The rule based fallback fills fixed answer templates from the evidence, so it is plainer but does not invent anything.
- The forecast is weak: a real but small gain over random alarms, about as good as a simple "incident in the last 6 hours" rule at 5 alerts a day, and 11 of its 18 warned incidents were flagged mainly because of the time of day.
- Most preventive actions are the generic playbook rule (68%), and most root cause candidates are the first alert line itself (83%).
- The Time Machine replays saved predictions. It is not a live stream.
- One dataset, one machine, from 2005. We have not tested on other logs yet.

## Using another dataset

`src/adapters/bgl_adapter.py` is the only file that knows what a raw BGL line looks like. To use other logs:

1. Write a new adapter in `src/adapters/`, for example `src/adapters/hdfs_adapter.py`, with a `parse_lines(lines)` function that returns `(dataframe, number_of_bad_lines)` and the same columns as the BGL adapter: `label`, `is_alert`, `timestamp`, `node`, `rack`, `midplane`, `component`, `level`, `content`. The names live in `src/common/schemas.py`.
2. Point the Reader at it (the import at the top of `src/day1/reader_agent.py`) and set `paths.raw_log` in `config/config.yaml`.
3. Map your own hierarchy onto `rack` and `midplane`. They are just two levels of "where": host and service in a web system, line and station in a plant. The Detective's node card level comes from the BGL node name format, so check it for your data.
4. Map your severity words onto `SEVERE_LEVELS` (ERROR, FATAL, SEVERE, FAILURE), or the Doctor sees no severe lines.
5. No labels? Put `-` in `label`. The Reader, Doctor, Skeptic and Detective timelines still work. Grading, precursor mining and the Forecaster need labelled incidents.
6. Replace the BGL specific parts of `config/config.yaml` (`alert_categories`) and `config/playbook.yaml`.

## Project structure

```
BSGWin/
├── app/                         Streamlit dashboard, only reads data/processed
│   ├── Home.py
│   ├── utils.py                 shared loaders (cached, refresh when the files change)
│   └── pages/                   1_Explore ... 6_Time_Machine
├── config/
│   ├── config.yaml              every setting and path, with comments
│   └── playbook.yaml            hand written operator actions (Recommender)
├── src/
│   ├── adapters/bgl_adapter.py  the only file that knows the raw BGL format
│   ├── common/                  config loader, schemas and IDs, time split, storage, logger
│   ├── day1/                    Reader, template miner, semantic merge, features, Doctor, Skeptic, findings, run_day1.py
│   ├── day2/                    incidents, Detective, Forecaster, Recommender, Advisor, evidence store, run_day2.py, prompts/
│   ├── evaluation/metrics.py    grading against the labels
│   └── orchestrator/graph.py    LangGraph StateGraph (batch and replay modes)
├── data/
│   ├── raw/                     put BGL.log here (never committed)
│   ├── processed/               pipeline outputs (never committed)
│   └── processed_test/          test mode outputs
├── docs/                        data contracts, demo script, presentation outline, overnight log, milestone PDFs
├── notebooks/01_eda.ipynb       first look at the data
├── tests/
├── requirements.txt             full pipeline
├── requirements-app.txt         dashboard container only
├── Dockerfile, docker-compose.yml, .dockerignore, .env.example
└── build-constraints.txt        makes pip build drain3 correctly
```

`app.py`, `run_day1.py`, `src/sentinel.py`, `src/pathologist.py`, `src/graph.py` and `outputs/` are our first Day 1 prototype. We keep them for reference; the current code does not use them.

## Data contracts

Every agent writes its own files to `data/processed/`, and the other agents, the Advisor and the dashboard read them. The columns, keys and ID formats are fixed in [docs/DATA_CONTRACTS.md](docs/DATA_CONTRACTS.md). Columns starting with `gt_` come from the labels and are never a model input.
