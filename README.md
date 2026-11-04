# Clinical-Trials Graph Repositioner

**Status: stopped on 2026-11-04. It did not achieve its goal, and this code is no longer being developed.**

**Research use only.** It takes no patient data and makes no treatment recommendations. Nothing in this repository is a suggestion to use any drug.

## What the project was

The aim was to find existing drugs worth testing in neurodevelopmental disorders (NDDs) such as autism, ADHD, Tourette syndrome, fragile X and Rett syndrome. The plan was to build a graph from three kinds of public data:

- **Trials:** which drugs have been tried for which conditions, from ClinicalTrials.gov.
- **Drug targets:** which genes each drug acts on, from ChEMBL, Open Targets and DrugCentral.
- **Disease biology:** which genes are tied to each disease, from human genetics in Open Targets, GenCC and SysNDD, with STRING and curated networks linking genes to each other.

Each candidate drug got two separate readings rather than one blended score:

- **Attention:** how likely is this pair to be tried, given where similar drugs and conditions have gone?
- **Support:** is there evidence, independent of trial activity, that the pair could work?

The output we wanted was high support with low attention: drugs with a biological reason to work that the field has not yet tried. The targets were a Q1 paper and a patent decision within about nine months.

The whole pipeline was built and run once on real data, covering 465,517 interventional trials, of which 152,461 had a matched drug and disease. It scored 11,017 drugs across 20 NDD groups. Models were tested "as of" past dates: each graph was rebuilt from what was public before its cutoff, then checked by automated leak tests.

## Why it failed

**The central bet was that a graph could find good candidates beyond drugs that directly hit a disease gene. On the development data it could not.** Without that, the project mostly restates what was already known.

Every number below comes from development windows. The sealed test windows were never opened. Details are in [the development run](docs/RESULTS_DEV_RUN.md). RR is a risk ratio: how many times more often something happens in one group than another.

### 1. Network biology added nothing

Gate 3 was the project's main test. It looked at 1,437 neuro-psychiatric drug and disease pairs first tried in 2005 to 2012 where the drug has no direct genetic support, of which 163 were approved. To pass, a network method needed either a top-decile RR of at least 1.5 with a confidence interval above 1, or a within-disease AUROC gain of at least 0.03 over direct support, with an interval excluding 0.

| Method | Top-decile RR (95% CI) | AUROC gain over direct support (95% CI) | Result |
|---|---|---|---|
| S2 network proximity | 0.98 (0.60 to 1.59) | -0.026 (-0.082 to 0.031) | Fail |
| S3 random walk, physical network | 1.11 (0.70 to 1.76) | -0.009 (-0.069 to 0.039) | Fail |
| S3 random walk, curated network | 1.18 (0.75 to 1.84) | -0.013 (-0.056 to 0.039) | Fail |
| S4 knowledge-graph embedding | 1.40 (0.93 to 2.12) | -0.008 (-0.046 to 0.037) | Fail |

This is the failure that matters most. The plan's response was to stop support-model work, keep network paths as explanation only and cancel the graph neural network. So the network tier never shipped, and the GNN (S5) was never run on real data.

There is one loose end. S6, a ranker combining support features, reached RR 1.79 (1.24 to 2.60). The plan does not count it for this gate, and the gate code wrongly reported a pass because of it until the code was corrected. It is one of four scorers tested, its training labels come from the current release, and it was not explained before the project stopped. It should not be read as a success.

### 2. What worked was already known, or does not find drugs

- **Direct genetic support predicts approval, but this is not new.** Among neuro-psychiatric pairs, 7 of 17 with direct support were approved, against 163 of 1,437 without: RR 3.63 (2.02 to 6.52). That rests on 17 pairs, and [published work](https://doi.org/10.1038/s41586-024-07316-0) already shows the general effect, at about 2.6-fold.
- **The trial network predicts what gets tried, not what works.** Collaborative filtering beat popularity at predicting new trials (11 against 6 hits in the top 100, AUROC 0.825 against 0.704). For approval, its AUROC within start year was 0.443, below chance. It forecasts the field's habits, which is not the same as finding an overlooked drug.
- **More complex models did no better.** On predicting new trials, a knowledge-graph embedding of the trial graph got 8 hits and indication flow got 10, against 11 for plain collaborative filtering.

### 3. NDD data is too thin to learn from or test on

- In the six years from 2015 to 2020, only 5 of the 11 main groups had at least 5 scorable new-drug events. They total 51 events, and 29 of those are autism. In two-year windows, only one or two groups qualify, so results there are mostly about autism.
- The direction test (H5) cannot be run: the cohort has 1 concordant and 3 discordant pairs.
- Dated genetic evidence is sparse this far back, with 6,648 gene and disease edges at the end of 2004 and 15,122 at the end of 2011.
- Fragile X has no drug with direct support at all.

Better models cannot fix any of this, and the sealed windows would not be much larger.

### 4. Smarter trial evidence did not clearly help

- **Filtering trial edges (H2):** counting only drugs under test, and weighting by outcome, did not beat raw co-occurrence. The role-filtered AP difference is -0.001 (-0.011 to 0.018).
- **Reading trial text:** this is the closest thing to a gain. Adding text to collaborative filtering improved AP by 0.018 (0.006 to 0.033) in the long window, and hits in the top 100 rose from 11 to 23. But the rule set in advance required a gain pooled across non-overlapping windows, which gave 0.017 (-0.010 to 0.041). The rule failed, so text was dropped.

### 5. The top candidates rest on unverified direction

The best tier, S-A, needs a drug to push a disease gene the right way. Of 1,958 direction records, none has been confirmed by a person: 1,947 say loss of function, 2 say gain of function and 9 are mixed. The main source (EVA) reports only loss of function here, so gain-of-function diseases are under-detected, and both S-A and the caution list inherit that error.

The list also needs an expert's eye. Voretigene neparvovec, a gene therapy for an inherited retinal disease, reaches S-A for autism through RPE65, and 76 of the 1,378 S-A and S-B rows are cytotoxic drugs. The flags show these things, but no one has reviewed them.

### 6. There is no strong case for a patent

No method beat simple baselines, so there is no clear inventive advantage to claim. This is a non-lawyer's reading, and no patent counsel reviewed it.

### 7. The human validation never happened

- **Gate 1 is incomplete.** Two annotators would need to complete 1,900 gold rows, so the precision of drug and condition matching is unknown. Matching agrees with Open Targets on 84.5% of our pairs, which is not the same thing.
- **Gate 2 is incomplete.** Every automated check passes, but 0 of 32 truth rows are adjudicated.
- **No clinician reviewed anything.** The blinded review packet was generated and never used.

The project stopped here because the first point removed the main reason to pay for this work.

## What did work

- **The leak audit.** A control scorer that keeps clinical evidence reaches a within-disease AUROC of 0.81, against 0.52 for clean support, and the audit flags it. A benchmark that lets trial evidence back in can look far better than it is. This is the most original result.
- **The evaluation harness.** Planted leaks were all caught, shuffled labels gave AUROC 0.501, and on the pilot's own definitions it came close to the pilot's numbers (popularity 0.785 against 0.762, collaborative filtering 0.868 against 0.862).
- **The split between entry and success.** Trial signals predict what gets tried and genetics predicts what gets approved. This held on development data.
- **The code.** Registry parsing, drug and condition matching, as-of graph building and the leak tests could be reused for another question.

## How far to trust this

- **"Failed" means it did not clear its own gate on development data.** It does not show that network medicine never works. The cohort is 2005 to 2012, when dated biology was thin, and the later cohort is sealed and untested.
- **The results are provisional.** Gates 1 and 2 are unfinished, so errors in matching or truth labels could still move them.
- **The final rerun was cut off.** The last mechanism file arrived late and added 34 target edges for 18 drugs. E1, H2, trial text, the pilot check and the positive control were re-run with it, and direct support's figures did not change. The network scorers in E2, the robustness checks and the release were not re-run. 7 of the 200 files in that table have no recorded hash.
- **Biology is not fully as-of.** No mechanism or network release predates 2019, so older folds use the earliest available, and each use is disclosed as a warning. The direction table is current. S5 and S6 labels come from the current release, because FDA and DailyMed reports carry no approval year.
- **Confidence intervals may be too narrow.** They resample candidates, not groups, and pooled results lean on autism.

## What is in this repository

- [Development run](docs/RESULTS_DEV_RUN.md): every result, and the bugs real data exposed
- [Architecture](docs/ARCHITECTURE.md), [implementation plan](docs/IMPLEMENTATION_PLAN.md) and [feasibility evidence](docs/feasibility/README.md)
- [`curation/`](curation/README.md): seed truth rows, blank gold samples and published gene lists

The data is not in the repository. `gr snapshot all` downloads it again. ChEMBL alone is 5.4 GB.

## Set up

Python 3.11 to 3.13. Use WSL2 on Windows, and keep data on a fast disk.

```bash
uv sync --extra dev --extra serve --extra chem
```

Optional extras are `ml` (embeddings and the ranker), `gnn` (the gated graph network), `text` (sentence embeddings of trial text), `llm` (paid adjudication of hard strings) and `track` (MLflow).

Set the data location. Everything generated goes there, and it is not tracked by git:

```bash
export GR_DATA_ROOT=~/graph-repositioner-data
```

## Run

The full download is large: ChEMBL alone is 5.4 GB compressed. Check free disk space first. The target footprint is under 40 GB.

```bash
gr snapshot all
```

```bash
gr ingest all
```

```bash
gr resolve drugs && gr resolve pubchem && gr resolve drugs && gr resolve conditions
```

```bash
gr evidence build
```

```bash
gr validate
```

```bash
gr evidence text
```

```bash
gr eval --task selftest
```

```bash
gr eval --task E1
```

```bash
gr eval --task E2
```

```bash
gr gate g3
```

```bash
gr eval --task TXT
```

```bash
gr eval --task robustness
```

```bash
gr release build 2027.1
```

```bash
gr serve data/releases/2027.1/release.duckdb
```

`dvc repro` runs the same stages with dependency tracking. The repository is already initialised for DVC, so a fresh clone needs no `dvc init`. `gr` must be on your PATH, and DVC expects data under `data/`, so link it first if `GR_DATA_ROOT` points elsewhere. Outputs use `cache: false`: DVC tracks hashes but keeps no second copy, because every output can be rebuilt from pinned sources.

No DVC stage opens a sealed window or spends money. Both stay deliberate acts for a person to run.

## Commands

| Command | Does |
|---|---|
| `gr snapshot` | Downloads pinned sources and records hashes. `--verify` checks them |
| `gr register` | Records a manually obtained file, such as a licensed source |
| `gr ingest` | Parses raw sources into staged tables |
| `gr resolve drugs`, `conditions` | Maps text to identifiers, and writes review queues |
| `gr resolve crosscheck`, `sample` | Compares with Open Targets; draws gold samples for annotators (`--kind drug`, `condition` or `role`) |
| `gr resolve pubchem`, `llm` | Optional lookups for hard strings. `llm` spends money and needs `--yes` |
| `gr evidence build` | Builds truth, trial evidence, biology and the ledger |
| `gr evidence text`, `embed` | Indexes trial text for A4, and encodes it for A4E. `embed` needs the `text` extra and downloads a model |
| `gr curation worksheet` | Writes direction and truth worksheets for curators. It never changes a decision |
| `gr validate` | Checks the data contracts and looks for orphan edges |
| `gr graph build` | Materialises one graph and runs the leak checks |
| `gr score` | Scores one disease and prints the top drugs |
| `gr eval --task` | Runs E0, E1, E2 (with E3), E4 (with E5), H2, TXT (text ablation), robustness, PILOT (pilot replication), CONTROL (positive control) or selftest. Proximity (S2) is slow across many diseases, so E2 runs it only if named in `--scorers` |
| `gr gate g1`, `g2`, `g3` | Decides a numeric gate from recorded reports |
| `gr review build`, `analyze` | Blinded clinician review with decoys |
| `gr labels` | Fetches openFDA label sections for the overlay |
| `gr release build` | Writes the read-only release |
| `gr serve`, `gr ui` | API and Streamlit view over a release |

## Evaluation rules that the code enforces

- A graph is rebuilt for each fold from its cutoff date. It is never made by masking a shared graph.
- Support graphs refuse trial-derived and label evidence.
- Leak tests L1 to L10 run on every graph build and evaluation.
- Sealed windows open only with `--unseal`, which is logged, and a second run needs `--force-rerun`.
- Truth tables hold citations and dates, and are never model features.

## Curated files

Human decisions live in [`curation/`](curation/README.md). The truth and direction seeds there are unadjudicated starting points, and evaluation ignores them unless told otherwise.

## Sensitivity sources

SFARI and DISGENET are not fetched. If you have cleared their terms, put the exports at `data/raw/sfari/manual/sfari_genes.csv` and `data/raw/disgenet/manual/disgenet_gda.tsv`, then re-run `gr evidence build`. They reach a graph only under `--profile academic`. Published gene lists in `curation/frozen_gene_lists/` reach a graph only when a run names them.

## Test

```bash
pytest
```

Tests needing optional packages are skipped if those packages are missing.
