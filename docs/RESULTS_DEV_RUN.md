# Development run: results

**Run on:** 2026-11-04, on the full ClinicalTrials.gov snapshot of 2026-11-03, Open Targets 26.09, ChEMBL 37, DrugCentral 2027, STRING 11.0 to 12.5, GenCC and SysNDD.

**Status: provisional, and the project has stopped.** This is the only run of the whole pipeline on real data, on development windows only. Gates 1 and 2 never finished, so nothing here should be reported as a finding. The sealed windows were not opened, so `logs/unseal.jsonl` does not exist, and the paid Claude step was not run. Reports were written to `data/eval/` and the release to `data/releases/2027.1/release.duckdb`. Neither is in the repository.

**The final rerun was cut off.** E1, H2, trial text, the pilot check and the positive control use the final inputs. The network scorers in E2, the robustness checks and the release were run just before the last mechanism file arrived.

## Summary

| Hypothesis | Development result | Reading |
|---|---|---|
| H1 Separation: trial signals predict entry, genetics predicts success | CF (A1) reaches macro AUROC 0.825 for entry but 0.443 for approval within start year. Direct support reaches 0.50 for entry among drugs with a target, and RR 3.63 for approval | Supported |
| H2 Evidence semantics: filtered edges beat raw | Role-filtered against raw, pooled AP difference -0.001 (-0.011 to 0.018). Outcome weights change almost nothing | Not supported for entry |
| H3 Cross-talk: CF beats popularity for entry | Pooled AP difference 0.008 (0.002 to 0.029). In the long window, 11 against 6 hits in the top 100 | Supported |
| H4 Extended support: network support enriches success beyond direct | Top-decile RR among pairs with no direct support: S2 0.98, S3 1.11, S4 1.40 (0.93 to 2.12) | Not supported |
| H5 Direction: concordant beats discordant | 1 concordant and 3 discordant pairs in this cohort | Cannot be tested here |

| Gate | Status | Why |
|---|---|---|
| G1 Trial evidence is valid | **Incomplete** | Needs two annotators on the gold samples in `curation/annotation/`. The cross-check with Open Targets is done, and its top disagreements need a person's sign-off |
| G2 The harness can be trusted | **Incomplete** | Every automated check passes. The truth tables still need adjudication: 0 of 32 rows are done |
| G3 Biology beyond direct evidence | **Fail** | None of S2 to S4 meets either criterion. As the plan sets out, S-A and S-B ship, network paths stay as explanation, and the GNN does not run |

## What went in

| Stage | Count |
|---|---|
| Interventional trials parsed | 465,517 |
| Trials with a matched drug and disease, in the evidence table | 152,461 |
| Evidence rows (trial, drug, disease) | 497,556 |
| Distinct drugs and diseases in evidence | 8,114 and 4,917 |
| Trials with strict NDD condition matching | 4,983 |
| Labelled pairs: approved, unapproved at a late stage, excluded | 6,050, 45,395, 30,759 |
| Trials with posted serious events | 41,172 |

## Entity resolution

Share of drug-like mentions, leaving out placebo and non-drug strings:

| Tier | All trials | NDD trials |
|---|---|---|
| Exact | 46.1% | 50.6% |
| Cleaned | 7.5% | 14.1% |
| Combination | 10.6% | 6.0% |
| `otherNames` | 3.8% | 5.7% |
| Names read from the mention | 5.6% | 3.6% |
| Registry MeSH | 3.8% | 2.7% |
| Research code | 1.1% | 0.7% |
| Open Targets text | 0.9% | 0.5% |
| PubChem or manual | 0.1% | 1.2% |
| **Unresolved or ambiguous** | **20.4%** | **14.9%** |

These are coverage figures. Precision needs the gold samples, so it stays unknown until G1.

**Cross-check with Open Targets.** We resolve 302,448 trial-drug pairs and Open Targets has 312,877. They agree on 255,539, which is 84.5% of ours and 81.7% of theirs. A first pass over the disagreements, which a person still has to confirm:

- **Only in Open Targets, 57,898 pairs in registry trials.** In 33,938 the text is the drug's own name, usually because Open Targets read beyond the listed interventions, as with a regimen named only "FOLFIRI" or conditioning drugs in a cell therapy trial. Those are often background treatment, not the drug under test. In 7,417 a class word was mapped to one product, such as "corticosteroid" to methylprednisolone or "influenza vaccine" to one strain. Some are plain errors, such as "doxorubicin" to epirubicin.
- **Only ours, 25,315 pairs in trials Open Targets covers.** 14,774 are in experimental arms and 8,420 are comparators.

## Stop reasons

The new text reader agrees with Open Targets' stop categories on 96.7% of the 17,113 trials where both give an answer. That is agreement between two readers, not accuracy. Measured against Open Targets, precision and recall are 0.73 and 0.63 for safety stops, 0.89 and 0.45 for lack of effect, and 0.96 and 0.74 for administrative stops. It is used only for stopped trials Open Targets leaves uncategorised, which added 738 trial outcomes.

## E1: does attention predict new trials?

Two-year windows leave only one or two groups with 5 positives, so ASD dominates them. The long window has more groups, and it is reported on its own because it overlaps the others.

Long window, 5 groups and 51 positives:

| Scorer | Macro AP | Hits in top 100 | Macro AUROC | AUROC among assessable drugs |
|---|---|---|---|---|
| A0 popularity | 0.010 | 6 | 0.704 | 0.704 |
| A1 CF | 0.022 | 11 | 0.825 | 0.825 |
| A2 indication flow | 0.017 | 10 | 0.789 | 0.789 |
| A3 trial graph embedding | 0.020 | 8 | 0.702 | 0.702 |
| S0 direct | 0.006 | 2 | 0.625 | 0.502 |
| S1 direction-gated | 0.006 | 1 | 0.623 | 0.499 |
| S3 propagation | 0.007 | 5 | 0.679 | 0.581 |
| S4 path query | 0.005 | 0 | 0.727 | 0.684 |

Pooled AP difference over popularity, across the three non-overlapping windows:

| Scorer | AP difference (95% CI) |
|---|---|
| A1 CF | 0.0080 (0.0017 to 0.0292) |
| A2 indication flow | 0.0065 (0.0008 to 0.0268) |
| A3 trial graph embedding | 0.0080 (0.0014 to 0.0177) |
| S0 direct | -0.0059 (-0.0113 to -0.0020) |
| S1 direction-gated | -0.0062 (-0.0113 to -0.0025) |
| S3 propagation | -0.0045 (-0.0090 to -0.0009) |
| S4 path query | -0.0048 (-0.0099 to -0.0013) |

Per group in the long window:

| Group | Positives | A0 AP, hits | A1 AP, hits | S0 AP, hits | S3 AP, hits |
|---|---|---|---|---|---|
| ASD | 29 | 0.030, 4 | 0.040, 5 | 0.008, 1 | 0.011, 2 |
| FragileX | 6 | 0.010, 1 | 0.023, 2 | 0.002, 0 | 0.003, 0 |
| PraderWilli | 5 | 0.002, 0 | 0.004, 0 | 0.002, 0 | 0.018, 2 |
| Rett | 6 | 0.004, 1 | 0.012, 1 | 0.002, 0 | 0.003, 1 |
| Tourette | 5 | 0.004, 0 | 0.030, 3 | 0.016, 1 | 0.001, 0 |

Skipped in the long window for too few positives: TSC (4), ADHD (3), Down (3), LGS (3), Dravet (2), Angelman (1). A positive has to be a drug already tried elsewhere, so ADHD has few even with many trials.

A3 first ran under-trained, recovering its own training edges at only 0.70. A learning rate of 0.01, chosen on training fit alone, lifts that to 0.998. S4 was already fitting well, at 0.985 and 0.994, and a higher rate made it worse, so its Gate 3 result stands.

## E2 and E3: does support predict success?

Cohort `dev_2005_2012`: 9,210 repurposing-type pairs first tried in 2005 to 2012, each scored as of the year before its first trial. Network scorers ran on the neuro-psychiatric stratum only.

| Stratum | Pairs with a target | Approved | Direct support RR (95% CI) | With direct support, approved | Pilot RR |
|---|---|---|---|---|---|
| All | 8,065 | 1,131 | 1.77 (1.20 to 2.63) | 19 of 77 | 3.22 |
| Non-oncology | 4,852 | 936 | 2.19 (1.44 to 3.33) | 13 of 31 | 3.14 |
| Neuro-psychiatric | 1,454 | 170 | 3.63 (2.02 to 6.52) | 7 of 17 | 4.30 |

The neuro-psychiatric result sits inside the pilot's range, which is what G2 checks, but it rests on 17 pairs. As-of biology is thin this far back: only 6,648 gene-disease seed edges existed at the start of the cohort. The pilot's rates used current biology, so lower figures here are expected.

| Neuro-psychiatric scorer | Within-disease AUROC | AUROC within start year |
|---|---|---|
| A0 popularity | 0.346 | 0.364 |
| A1 CF | 0.425 | 0.443 |
| S0 direct | 0.515 | 0.588 |
| S1 direction-gated | 0.507 | 0.574 |
| S2 proximity | 0.489 | 0.537 |
| S3 propagation | 0.506 | 0.541 |
| S4 path query | 0.507 | 0.523 |
| S6 ranker | 0.533 | 0.523 |

**Gate 3.** Among the 1,437 neuro-psychiatric pairs with no direct support:

| Scorer | Top-decile RR (95% CI) | Within-disease AUROC gain over direct (95% CI) | Counts for G3 |
|---|---|---|---|
| S2 proximity | 0.98 (0.60 to 1.59) | -0.026 (-0.082 to 0.031) | Yes |
| S3 propagation, physical network | 1.11 (0.70 to 1.76) | -0.009 (-0.069 to 0.039) | Yes |
| S3 propagation, curated network | 1.18 (0.75 to 1.84) | -0.013 (-0.056 to 0.039) | Yes, as a sensitivity run |
| S4 path query | 1.40 (0.93 to 2.12) | -0.008 (-0.046 to 0.037) | Yes |
| S6 ranker | 1.79 (1.24 to 2.60) | 0.018 (-0.026 to 0.062) | No |

**S6 does not decide G3.** The plan defines the gate on S2 to S4. The gate code first took every network scorer and reported a pass because of S6, so it was corrected to match the plan, after that result had been seen. The signal itself remains unexplained:

- It leans on S3 and pathway overlap (importance 1,982 and 794, with S0 at 24).
- It is one of four scorers tested, and its training labels come from the current release, because FDA and DailyMed reports carry no approval year.
- It does not seem to be just counting annotated targets: its correlation with target count is 0.02, and a count of targets gives RR 0.70.

It was not explained before the project stopped, and it should not be read as a pass.

**A caution on within-disease AUROC.** A plain count of a drug's mechanism targets, which knows nothing about the disease, reaches 0.591 on these pairs, above every scorer here. Approved drugs simply have better-curated mechanisms, and the mechanism tables all postdate this cohort. Any claim based on that metric needs this control beside it.

## Harness checks

| Check | Result |
|---|---|
| Planted disease, clinical and future-biology leaks | All caught (L2, L3, L5) |
| Shuffled labels | AUROC 0.501 |
| Leak tests on every graph | No failures. Version fallbacks are disclosed as warnings |
| Pilot repeated on its own definitions, long window | Popularity 0.785 against 0.762, CF 0.868 against 0.862, tolerance 0.03 |
| Direct support, neuro-psychiatric | RR 3.63, in the pilot's range of 2.65 to 6.36 |
| Positive control keeping clinical evidence | Within-disease AUROC 0.805 against 0.515 for clean support, and the audit flags it |

The positive control also shows the size of the leak: keeping clinical evidence lifts within-disease AUROC from 0.52 to 0.81.

**The pilot comparison changed during this run.** The role-filtered long window gives popularity 0.704 and CF 0.825, which misses the pilot by more than the tolerance. The pilot used raw edges and raw events and ran open-ended into what is now sealed, so it asks an easier question. The check now uses the pilot's own definitions, as the plan's "comparable runs" allows. An exact repeat would need the sealed window. The tolerance did not change.

## H2: trial edge semantics

All modes rank the same candidates against the same events. An earlier version let the events vary by mode, which made raw edges look far better than they are.

| Comparison | Pooled AP difference (95% CI) | Long window |
|---|---|---|
| Role-filtered against raw | -0.001 (-0.011 to 0.018) | -0.004 (-0.008 to -0.001) |
| Outcome-aware against raw | -0.001 (-0.011 to 0.018) | -0.003 (-0.008 to -0.001) |
| Outcome-aware against role-filtered | 0.000 (0.000 to 0.001) | 0.000 (0.000 to 0.000) |

Filtering does not help predict entry. A comparator mention still signals interest in a drug. Filtering may still matter for meaning and for evidence cards, but this test does not show that.

## Trial text (WP3.6)

**Decision under the rule set in advance: drop.** The rule needs the pooled AP difference over A1, across non-overlapping development windows, to have a lower bound above zero.

| Scorer | Pooled AP over A1 (95% CI) | Long window AP over A1 (95% CI) | Long window hits in top 100 |
|---|---|---|---|
| A5 CF + TF-IDF | 0.017 (-0.010 to 0.041) | 0.018 (0.006 to 0.033) | 23 |
| A5E CF + embeddings | 0.016 (-0.015 to 0.043) | 0.014 (0.002 to 0.028) | 19 |
| A4 TF-IDF alone | 0.011 (-0.020 to 0.041) | 0.017 (-0.002 to 0.061) | 14 |
| A4E embeddings alone | 0.002 (-0.025 to 0.061) | 0.007 (-0.008 to 0.055) | 11 |
| A1 CF, for reference | | | 11 |

The rule fails, and the release stays on A1. The long window, which has more groups, points the other way. The pooled test rests mostly on ASD because few groups qualify in two-year windows. Had the project continued, whether to carry A5 to the freeze would have needed a recorded decision before the sealed run.

Records with no update after the cutoff (A4S) still do well, with long-window AP 0.059 against A4's 0.048, so post-cutoff editing is not what drives this.

## Direction

The computed direction table has 1,958 rows: 1 curated, 1,946 loss of function, 2 gain of function and 9 mixed. EVA supplies most of it and reports only loss of function, so gain-of-function diseases are under-detected and a computed loss of function can be wrong. S-A and the caution list both depend on this. The release says so, and each support path on a card names its mechanism source. The table is not as-of, so S1 in backtests sees current direction.

Among pairs with direct support in the cohort: 1 concordant (1 approved), 3 discordant (2 approved), 73 unknown (16 approved). H5 needs more data or later cohorts.

## Robustness

| Check | Result |
|---|---|
| Network swap | Curated network behaves like STRING physical: top-decile RR 1.18 against 1.11 |
| Frozen lists, ASD | Direct drug overlap with default seeds: Jaccard 0.20 (Fu FDR 0.001), 0.22 (Fu FDR 0.05), 0.26 (Satterstrom) |
| Frozen list, ADHD | Demontis names 13 direct drugs and none are among the 346 from default seeds |
| Frozen lists in folds | All four were published after every development cutoff, so they get no fold test here |
| Academic profile | Skipped: SFARI's terms are unconfirmed and DISGENET needs an account |
| Novel mechanisms, ASD long window | 7 of 29 positives have a mechanism new to the group. A1 AUROC 0.790, popularity 0.718, S0 0.673, S3 0.633 |
| Drug class holdout, ASD | Removing psycholeptics (N05, 5 positives) lowers A1's AP from 0.040 to 0.029. CF is not carried by one class |
| Group kinds | CF's AP over base rate: 18.7 polygenic, 11.1 monogenic. S0: 8.6 and 1.6. S3: 1.7 and 8.1. Few groups, so read this as a prompt to look further |

S0's AP moves with tie-breaking when positives are few, so small S0 changes in these tables mean little.

## Release 2027.1

| Item | Count |
|---|---|
| Candidate rows (11,017 drugs, 20 groups) | 220,340 |
| S-A / S-B | 244 / 1,134 |
| Caution | 421 |
| Low / not assessable | 155,041 / 63,500 |
| Evidence cards | 2,348 |

The network tier is off, as G3 requires. Every S-A, S-B and caution drug, and every drug tried in a group, has a card. Fragile X has no S-A or S-B drugs at all, as the feasibility work predicted. The API and UI were both driven against this release with no errors. The blinded packet is in `data/review/`, with 200 items, 100 of them candidates, and its key must not go to reviewers.

These are unreviewed research hypotheses, and some look wrong. Voretigene neparvovec appears as S-A for ASD through RPE65, for example, and its flags show it is a gene therapy needing delivery. Cards exist so that a reader can see why.

## Known limits

- **Mechanism table:** the last 2022 file arrived late, because EBI's server was down for about two hours. It added 34 target edges for 18 drugs. Direct support's figures did not change when re-run on it, but the network scorers in E2, the robustness checks and the release were not re-run. 7 of the 200 files in that table have no recorded hash.
- **Older biology is not fully as-of.** No mechanism or network release predates 2019 or 2022, so development folds use the earliest available, with the disclosed L5 warning. Drug activity (ChEMBL 37) and DrugCentral are current.
- **STRING versions differ in size:** 387,000 edges in 11.0, 163,000 in 11.5, 170,000 in 12.0 and 412,000 in 12.5, after the same channel filter. Comparisons across folds inherit this.
- **Registry text** is the snapshot's wording, not the wording at posting. A4S exists to check this.
- **S5 and S6 labels** come from the current release, as explained in `evaluate.tasks.training_pairs`.
- **Bootstrap intervals** resample candidates, not groups, so they ignore correlation within a group and may be too narrow.
- **Pooled tests** rest largely on ASD.

## Bugs that only real data showed

All are fixed, with tests.

| Bug | Effect |
|---|---|
| Noisy synonyms made common drugs ambiguous | Cisplatin, metformin and others failed the exact tier. Ambiguous mentions fell from 14,545 to about 3,400 |
| Only the first hit in `otherNames` counted | Regimens lost their other drugs |
| TSC filed under tumours counted as its own cancer | Every TSC trial was treated as a study population, leaving the group empty |
| H2 changed its events with the edge mode | Raw edges looked better than they are |
| G3 counted S6 | A false pass. The plan names S2 to S4 |
| Evidence cards were capped at 200 per group | Risperidone had no ASD card |
| One openFDA server error stopped label fetching | It now records that drug as unknown and asks again next run |
| "Data and Safety Monitoring Board" read as a safety stop | Wrong outcome class |
| Retired Ensembl IDs in old mechanism tables | 22 edges to unknown genes, now dropped and counted |

One was a process error. Reusing earlier downloads left renamed copies beside the real files, which doubled Open Targets tables. It was caught before any evaluation, and `gr snapshot` now refuses a part that is not in the release listing.

## What a restart would need from people

1. **Gold annotations, for G1.** Two annotators complete `curation/annotation/drug_sample.csv` (800 rows), `condition_sample.csv` (800) and `role_sample.csv` (300). Then run `gr eval --task E0` and `gr gate g1`.
2. **Top Open Targets disagreements, for G1.** Confirm the first pass above.
3. **Truth adjudication, for G2.** `data/review/truth_todo.csv` lists 32 seed rows and 56 suggestions. PubMed citations are filled in for the six failure seeds, but they stay `seed_needs_adjudication`.
4. **Direction review.** `data/review/gene_direction_todo.csv` lists 195 rows across 150 genes, most-used first. DRD2 and the GABA receptors matter most.
5. **Decision on trial text.** See above.
6. **Licences.** Clear SFARI and get a DISGENET account if you want the academic sensitivity run.

## Reproduce

```bash
gr ingest all && gr resolve drugs && gr resolve pubchem && gr resolve drugs && gr resolve conditions && gr resolve crosscheck
```

```bash
gr evidence build && gr validate && gr evidence text && gr evidence embed && gr curation worksheet
```

```bash
gr eval --task selftest && gr eval --task PILOT && gr eval --task CONTROL && gr eval --task H2 --scorers A0,A1 && gr eval --task TXT && gr eval --task robustness
```

```bash
gr eval --task E1 --scorers A0,A1,A2,S0,S1,S3,A3,S4
```

```bash
gr eval --task E2 --scorers A0,A1,S0,S1,S3,S2,S4,S6
```

```bash
gr eval --task E2 --scorers S0,S1 --name E2_direction && gr eval --task E4 --scorers A1,S0,S1,S3 --include-seed-truth
```

```bash
gr gate g1; gr gate g2; gr gate g3; gr release build 2027.1
```

```bash
gr labels --release data/releases/2027.1/release.duckdb && gr release build 2027.1 && gr review build data/releases/2027.1/release.duckdb
```

`gr eval --task E4 --include-seed-truth` labels its report as unadjudicated, so it is not a result.
