# Feasibility evidence

**Run on:** 2026-11-04, with ClinicalTrials.gov data dated 2026-11-03 (API 2.0.5) and Open Targets Platform 26.09.

This memo records what was measured before the architecture was written, and where those measurements correct the original brief. [ARCHITECTURE.md](../ARCHITECTURE.md) and [IMPLEMENTATION_PLAN.md](../IMPLEMENTATION_PLAN.md) depend on it.

## How far to trust these numbers

These are **planning estimates, not research results**. They are good enough to choose a design, and not good enough to publish.

- Entity mappings come from a current release, so they are not fully as-of.
- Open Targets mappings still contain comparator drugs in the backtests.
- The mechanism table and networks are current-release, so they are not as-of. This favours the biology signals.
- Genetic support in the approval analyses is also current-release.
- "Unapproved" pairs include ones still in development.
- Test windows overlap across cutoffs, and no multiple-testing correction was applied.
- The direction result is clustered in a few genes, so its pairs are not independent.

The architecture's evaluation design exists to remove each of these.

## Main findings

| # | Finding | Measured | Design consequence |
|---|---|---|---|
| 1 | Entry and approval have different predictors | CF AUROC 0.90 for entry and 0.45 for approval. Genetic support AUROC 0.50 for entry, RR 4.3 for approval | Two axes, no blended score |
| 2 | Trial evidence leaks into "biology" | Risperidone for ASD: joint rank 1 → 122 of 4,178 after removing `clinical_precedence` | Tagged leakage classes; support graph is trial-free |
| 3 | AUROC has a high floor | Disease-blind popularity: mean AUROC 0.80 across 401 diseases | AP and hits@k are primary; floors reported beside any AUROC |
| 4 | Published "approved" labels are unreliable | Oxytocin for ASD, altropane and dasotraline for ADHD marked APPROVAL; three real approvals missed | Curated, cited truth tables |
| 5 | Direction matters | 144 of 166 direction-resolved direct candidates point the wrong way | Direction is a gate, with hand curation |
| 6 | Propagation is unproven | No approval gain over direct support; among pairs with no direct support, RR 1.27 with CI crossing 1 on a curated network | Gate 3 decides whether it ships |
| 7 | As-of data is simpler than expected | Open Targets association tables include yearly cumulative scores | One release can serve most folds |
| 8 | Existing mappings can be reused | 95.9% trial coverage; 83-89% pair agreement with an independent naive resolver | Reuse at global scale, review NDD by hand |
| 9 | The NDD set is small enough to review | 1,691 drug-like trials, 1,303 unique drug strings | Full manual review is affordable |

## Detail

### Corpus scale

Every row after the first two counts interventional studies only.

| Measure | Count |
|---|---|
| All studies | 610,050 |
| Interventional | 465,517 |
| With a DRUG intervention | 202,624 |
| With a BIOLOGICAL intervention | 28,265 |
| With a DIETARY_SUPPLEMENT intervention | 18,001 |
| With results posted | 76,115 |
| Terminated / withdrawn | 30,078 / 13,969 |
| Includes children | 79,164 |

### NDD trials

Strict means a condition or registry MeSH term matches the group. "Hits" is the raw API search count, which also matches MeSH ancestors, so it overstates some groups: 2,874 hits vs 452 strict for intellectual disability and developmental delay.

| Group | API hits | Strict | Drug-like | Phase 2+ | Phase 3+ | Stopped | With results | Includes children |
|---|---|---|---|---|---|---|---|---|
| ADHD | 1,626 | 1,521 | 679 | 562 | 435 | 57 | 285 | 431 |
| ASD | 1,897 | 1,844 | 446 | 323 | 120 | 55 | 152 | 382 |
| Tourette and tics | 240 | 216 | 82 | 63 | 29 | 17 | 37 | 60 |
| Down | 310 | 294 | 73 | 53 | 21 | 11 | 21 | 44 |
| Fragile X | 94 | 94 | 72 | 56 | 17 | 9 | 22 | 46 |
| Prader-Willi | 110 | 107 | 71 | 59 | 33 | 19 | 23 | 57 |
| Intellectual disability, developmental delay | 2,874 | 452 | 70 | 46 | 28 | 5 | 13 | 53 |
| TSC | 88 | 78 | 62 | 56 | 25 | 8 | 28 | 44 |
| Rett | 67 | 67 | 47 | 40 | 18 | 7 | 14 | 44 |
| Dravet | 65 | 49 | 44 | 40 | 25 | 10 | 18 | 40 |
| Lennox-Gastaut | 56 | 54 | 43 | 38 | 30 | 10 | 20 | 39 |
| Angelman | 30 | 30 | 26 | 18 | 9 | 5 | 8 | 25 |
| Learning disorders | 135 | 294 | 25 | 16 | 12 | 1 | 8 | 20 |
| 22q11 | 31 | 30 | 19 | 11 | 2 | 4 | 9 | 17 |
| Phelan-McDermid | 17 | 15 | 12 | 10 | 2 | 0 | 5 | 12 |
| Language disorders | 157 | 145 | 9 | 8 | 1 | 0 | 0 | 7 |
| CDKL5 | 65 | 10 | 7 | 7 | 3 | 0 | 3 | 7 |
| Fetal alcohol | 61 | 59 | 7 | 5 | 2 | 0 | 3 | 6 |
| Williams | 12 | 12 | 6 | 5 | 2 | 0 | 2 | 6 |
| Coordination disorder | 58 | 46 | 1 | 0 | 0 | 0 | 0 | 1 |

Learning disorders show more strict matches than hits because the pooled set includes studies retrieved by other group queries.

**Union:** 5,051 strict interventional trials, 1,691 of them drug-like. 107 match more than one group. The union also includes a generic "neurodevelopmental disorder" query (4,461 hits, 234 strict, 46 drug-like), which is not a row above.

| Attribute | Breakdown of the 1,691 |
|---|---|
| Phase | Phase 2: 467. Phase 3: 406. Phase 4: 299. N/A: 179. Phase 1: 157. Phase 1/2: 84. Phase 2/3: 64. Early Phase 1: 35 |
| Status (top) | Completed 1,105. Recruiting 142. Terminated 136. Unknown 126. Withdrawn 65 |
| Purpose (top) | Treatment 1,474. Basic science 72. Other 46. Diagnostic 34 |

A Phase I-III filter would drop the Phase 4 and N/A trials: 478, or 28%.

**Arm roles across 2,202 drug mentions:** experimental 71.0%, comparator-only 18.6%, no arm link 7.6%, other arm 2.8%.

**Condition role:**

| Group | Seizures in title or primary outcome | Cancer condition listed | Lists more than one condition |
|---|---|---|---|
| CDKL5 | 100% | 0% | 71% |
| Lennox-Gastaut | 74% | 0% | 51% |
| Dravet | 61% | 0% | 52% |
| TSC | 35% | 8% | 66% |
| Down | 3% | 10% | 53% |
| ASD | 1% | 1% | 36% |
| ADHD | 1% | 0% | 27% |
| Fragile X | 0% | 0% | 25% |
| Rett | 4% | 0% | 9% |

### Drug resolution

A naive five-tier resolver using only an Open Targets dictionary resolved 82.6% of mentions and 73.9% of the 1,303 unique strings. Coverage is measured here, but precision is not. WP1.5 measures it.

Unresolved strings fall into three kinds:

- Research codes: `gtx-102`, `tsha-102`, `etx101`, `kp415`, `zx008`, which is fenfluramine.
- Non-drugs filed under drug-like types: "blood samples", "whole-exome sequencing", stem cells, microbiota transplants.
- Vague phrases: "stimulant therapy", "FDA approved medications for ADHD".

The first attempt at strict matching also failed in an instructive way. The pattern `tic disorder` matched inside "autis**tic disorder**", inflating Tourette to 1,074 trials against a corrected 216.

### Reusing Open Targets

`clinical_report` holds 289,954 rows, of which 230,989 come from ClinicalTrials.gov through AACT. It provides mapped drug and disease IDs, stage and stop-reason categories.

| Check | Result |
|---|---|
| NDD drug-like trials present | 1,622 of 1,691 (95.9%) |
| Agreement with the naive resolver, on shared trials | 1,460 pairs of 1,633 naive (89%) and of 1,755 Open Targets (83%) |
| Comparator-only among its name-matched drug entries | 169 of 1,052 (16%) |
| Main disagreement type | Salt and stereo forms, such as methylphenidate and amphetamine forms |
| Explicit failure categories on NDD trials | Negative 24, safety 1, against enrolment 50 and business 50 |

### Circularity

Each drug was scored by its best target's Open Targets association, with and without `clinical_precedence`. The harmonic scoring was re-implemented first and matched the published ASD overall score (median error 3e-6). Ranks are among 4,178 mechanism-annotated drugs, and ties share a rank.

| Disease | Drug | With clinical | Without |
|---|---|---|---|
| ASD | Risperidone | 1 | 122 |
| ASD | Aripiprazole | 1 | 122 |
| ADHD | Methylphenidate | 1 | 684 |
| ADHD | Atomoxetine | 27 | 761 |
| ADHD | Guanfacine | 63 | 1,049 |
| Tourette | Haloperidol | 1 | 34 |
| TSC | Everolimus | 1 | 1,746 |
| Dravet | Fenfluramine | 53 | 466 |
| Dravet | Cannabidiol | 96 | 1,040 |
| Rett | Trofinetide | No target | No target |

Many of the top 100 "associated" genes lose over half their score once the clinical source is removed: Fragile X 89, Dravet 85, Prader-Willi 51, Tourette 48, Lennox-Gastaut 44, Down 31, Rett 29, ADHD 13, TSC 12, ASD 11.

Also, 55% of approved pairs (mean across diseases) already have a same-disease trial edge. So a plain lookup "recovers" over half of known indications if trial edges stay in the graph.

### AUROC floor

Approved indications across the 401 diseases with at least 5 approved drugs. The score is each drug's trial count, with trials for the evaluated disease removed, so it knows nothing about the disease.

| Metric | Value |
|---|---|
| Mean AUROC | 0.796 |
| Median AUROC | 0.808 |
| Mean AP | 0.024 |
| Mean base rate | About 0.2% |

### Label quality

`clinical_indication` was checked for known cases.

| Pair | Record | Source of record | Reality |
|---|---|---|---|
| Oxytocin, ASD | APPROVAL | TTD, ClinicalTrials.gov | [Negative phase 2, P=0.61](https://escholarship.org/uc/item/3t5731hc) |
| Altropane, ADHD | APPROVAL | TTD | Imaging agent |
| Dasotraline, ADHD | APPROVAL | TTD, ClinicalTrials.gov | Investigational |
| Caffeine, ADHD | APPROVAL | ATC | Class membership |
| Modafinil, ADHD | APPROVAL | ATC, ClinicalTrials.gov | Class membership |
| Fenfluramine, Lennox-Gastaut | PHASE_3 | ClinicalTrials.gov | [FDA approved March 2022](https://www.ucb.com/newsroom/press-releases/article/us-fda-approves-finteplar-vfenfluramine-oral-solution-for-treatment-of-seizures-associated-with-lennox-gastaut-syndrome-lgs) |
| Diazoxide choline, Prader-Willi | PHASE_3 | TTD, ClinicalTrials.gov, EMA | [FDA approved March 2025](https://www.drugs.com/newdrugs/fda-approves-vykat-xr-diazoxide-choline-hyperphagia-prader-willi-syndrome-6483.html) |
| Ganaxolone, CDKL5 | No record under this ID family | n/a | [FDA approved March 2022](https://www.fda.gov/drugs/news-events-human-drugs/fda-approves-drug-treatment-seizures-associated-rare-disease-patients-two-years-age-and-older) |
| Leucovorin, ASD | PHASE_2_3 | ClinicalTrials.gov | Correctly not approved. [The March 2026 label](https://www.factcheck.org/2026/03/no-broad-autism-approval-for-leucovorin-despite-fda-commissioners-prior-suggestions/) covers FOLR1-variant cerebral folate deficiency |

The ADHD `APPROVAL` list holds 43 drugs, which is far too many, and includes other nootropic-class agents. Ten groups have no approved drug in this table, including Fragile X, Angelman, Phelan-McDermid, Down, and CDKL5 (where the ganaxolone record is missing).

### Trial entry backtest

For each cutoff T, candidates are drugs with an earlier trial outside the group and none inside it. A positive is a first trial in the group after T. Groups need at least 5 positives. Seeds are as-of. Network and mechanism tables are current. Curated means IntAct, Reactome and SIGNOR, and STRING means combined score ≥0.7, which includes text mining.

Macro AUROC:

| T | Groups | Positives | Popularity | CF | Direct | Propagation, curated | Propagation, STRING |
|---|---|---|---|---|---|---|---|
| 2016 | 9 | 128 | 0.762 | **0.862** | 0.540 | 0.644 | 0.703 |
| 2018 | 7 | 90 | 0.781 | **0.896** | 0.504 | 0.641 | 0.696 |
| 2020 | 5 | 58 | 0.863 | **0.932** | 0.567 | 0.737 | 0.775 |
| 2022 | 2 | 31 | 0.942 | **0.957** | 0.551 | 0.801 | 0.838 |

Macro AP (base rate about 0.2%):

| T | Popularity | CF | Direct | Propagation, curated | Propagation, STRING |
|---|---|---|---|---|---|
| 2016 | 0.0195 | **0.0538** | 0.0055 | 0.0076 | 0.0120 |
| 2018 | 0.0181 | **0.0580** | 0.0049 | 0.0072 | 0.0107 |
| 2020 | 0.0214 | **0.0534** | 0.0044 | 0.0120 | 0.0163 |
| 2022 | 0.0446 | **0.0776** | 0.0041 | 0.0105 | 0.0144 |

Biology AUROC within mechanism-annotated drugs only (removes the coverage penalty):

| T | Direct | Propagation, curated | Propagation, STRING |
|---|---|---|---|
| 2016 | 0.511 | 0.498 | 0.683 |
| 2018 | 0.502 | 0.528 | 0.707 |
| 2020 | 0.541 | 0.666 | 0.770 |
| 2022 | 0.568 | 0.664 | 0.754 |

ASD alone, hits in the top 100 of about 6,000 to 7,000 candidates, as popularity / CF / direct / curated / STRING:

| T | Positives | Hits |
|---|---|---|
| 2016 | 53 | 11 / 17 / 1 / 1 / 6 |
| 2018 | 41 | 8 / 13 / 3 / 2 / 2 |
| 2020 | 30 | 7 / 12 / 2 / 2 / 3 |
| 2022 | 24 | 6 / 11 / 1 / 2 / 2 |

A separate run combined CF with a current-release biology score by rank sum. It lowered AP at every cutoff tested, for example from 0.0580 to 0.0195 at T=2018, 0.0534 to 0.0260 at T=2020, and 0.0776 to 0.0583 at T=2022.

### What predicts approval

Pairs that reached Phase 2 or later, with a mechanism-annotated drug. Approved requires a regulator or label report; unapproved has no such report. Support means a directly associated target with a curated genetic score ≥0.5. Popularity and CF are as-of the pair's first trial.

All pairs:

| Stratum | Pairs | Approved | RR for genetic support (95% CI) |
|---|---|---|---|
| All | 32,592 | 2,800 | 3.50 (3.22-3.82) |
| Non-oncology | 17,988 | 2,191 | 2.95 (2.69-3.23) |
| Neuro and psychiatric | 5,330 | 459 | 4.22 (3.49-5.10) |
| Psychiatric | 1,883 | 172 | 4.35 (3.30-5.75) |

Repurposing-type pairs (drug already tested elsewhere):

| Stratum | Pairs | Approved | With support | Without support | RR (95% CI) |
|---|---|---|---|---|---|
| All | 28,988 | 2,015 | 273/1,296 | 1,742/27,692 | 3.35 (2.99-3.76) |
| Non-oncology | 15,582 | 1,577 | 238/914 | 1,339/14,668 | 2.85 (2.53-3.22) |
| Neuro and psychiatric | 4,670 | 308 | 52/234 | 256/4,436 | 3.85 (2.95-5.03) |
| Psychiatric | 1,581 | 117 | 30/145 | 87/1,436 | 3.41 (2.34-4.98) |

Raw popularity and CF look strongly negative here (AUROC 0.30-0.42), but raw values rise with calendar time while recent pairs have had less time to be approved. So the calendar-adjusted cohort below is the one to rely on, using first trials from 2005 to 2015 and ranking those signals within each start year:

| Stratum | Pairs | Approved | RR for support (95% CI) | AUROC support | AUROC popularity | AUROC CF |
|---|---|---|---|---|---|---|
| All | 12,202 | 941 | 3.22 (2.74-3.79) | 0.558 | 0.374 | 0.435 |
| Non-oncology | 7,135 | 750 | 3.14 (2.65-3.72) | 0.560 | 0.384 | 0.500 |
| Neuro and psychiatric | 2,143 | 138 | 4.30 (2.91-6.36) | 0.578 | 0.352 | 0.451 |

Support's AUROC is modest because few pairs have support at all: it is a high-specificity signal with low coverage. These RRs agree in direction with the published 2.6-fold estimate ([Minikel 2024](https://doi.org/10.1038/s41586-024-07316-0)).

### Does propagation add anything?

On repurposing-type neuro and psychiatric pairs (seeds not as-of):

| Test | Result |
|---|---|
| Discrimination (3,677 pairs, 262 approved) | Pooled AUROC: direct 0.585, propagated 0.569. Within-disease across 66 diseases: direct 0.549, propagated 0.554 |
| Coverage, curated network (no-direct-support pairs, 3,443) | Top decile 26/345 vs rest 184/3,098. RR 1.27 (0.85-1.88). AUROC 0.495 |
| Coverage, STRING ≥0.7 (no-direct-support pairs, 3,391) | Top decile 33/340 vs rest 177/3,051. RR 1.67 (1.17-2.38). AUROC 0.563 |

STRING's score includes text mining and is not as-of, so its gain could be real signal or leak. Gate 3 tests this cleanly.

### Seeds over time and by group

Curated genes with score ≥0.5, reconstructed from the yearly history. Evidence with no date is excluded: 11.7% of `genomics_england` pairs, 7.8% of `orphanet`, 2.8% of `gene2phenotype`. "Druggable" counts seeds that are a known drug target today.

| Group | 2012 | 2014 | 2016 | 2018 | 2020 | 2022 | 2024 | 2026 | Druggable |
|---|---|---|---|---|---|---|---|---|---|
| ID | 74 | 117 | 191 | 266 | 430 | 506 | 534 | 572 | 82 |
| GDD | 25 | 43 | 66 | 137 | 211 | 268 | 274 | 279 | 43 |
| ADHD | 1 | 2 | 3 | 10 | 39 | 183 | 208 | 209 | 24 |
| ASD | 18 | 20 | 25 | 40 | 88 | 161 | 195 | 199 | 30 |
| Tourette | 2 | 2 | 2 | 2 | 15 | 15 | 15 | 15 | 4 |
| LGS | 1 | 4 | 5 | 6 | 8 | 8 | 8 | 10 | 4 |
| Dravet | 5 | 6 | 6 | 7 | 7 | 7 | 7 | 9 | 4 |
| Angelman | 1 | 3 | 3 | 3 | 5 | 6 | 6 | 6 | 1 |
| Rett | 2 | 2 | 5 | 6 | 6 | 6 | 6 | 6 | 2 |
| Prader-Willi | 1 | 3 | 3 | 3 | 4 | 4 | 5 | 6 | 0 |
| Fragile X | 1 | 1 | 4 | 4 | 5 | 5 | 5 | 5 | 0 |
| 22q11 | 1 | 1 | 4 | 4 | 4 | 4 | 5 | 5 | 0 |
| TSC | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 4 | 1 |
| CDKL5 | 1 | 1 | 1 | 1 | 1 | 2 | 3 | 4 | 2 |
| Down | 1 | 1 | 1 | 2 | 2 | 3 | 3 | 3 | 1 |
| Williams | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 2 | 1 |
| Phelan-McDermid | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |

The direction preview below uses current scores, which include undated evidence, so a few of its counts are slightly higher than this table's: Angelman is 7 there and 6 here.

### Direction of effect

Untried drug-group pairs where the drug directly targets a curated seed gene. Direction comes from Gene2Phenotype, for the same group or the generic NDD branch. A drug is concordant if it acts in the direction that opposes the disease mechanism: loss of function needs restoring, and gain of function needs reducing.

| Group | Candidates | Concordant | Discordant | Unknown |
|---|---|---|---|---|
| ID | 569 | 12 | 67 | 490 |
| GDD | 351 | 3 | 33 | 315 |
| ADHD | 338 | 3 | 15 | 320 |
| ASD | 315 | 4 | 29 | 282 |
| LGS | 123 | 0 | 0 | 123 |
| Tourette | 119 | 0 | 0 | 119 |
| Dravet | 115 | 0 | 0 | 115 |
| Other groups | 94 | 0 | 0 | 94 |
| **Total** | **2,024** | **22** | **144** | **1,858** |

Examples flagged discordant for ASD are amantadine and felbamate (GRIN2A, GRIN2B) and tranylcypromine and other MAO inhibitors (MAOA). The most druggable ASD gene, SCN2A, has 53 drugs, all blockers, and no direction entry in this data, so it counts as unknown and needs hand curation. On the disease side, only 666 of 1,378 curated seeds have any Gene2Phenotype direction. On the drug side, 92.1% of mechanism rows have a usable sign.

The pattern is expected: most drugs inhibit, and many NDD genes are loss-of-function. **These lists show why a gate is needed. They are not recommendations.**

### Mechanism coverage

Of 355 resolved NDD trial drugs, 237 (66.8%) have a mechanism target. Of the remaining 118, DrugCentral adds 41 and ChEMBL potent human activity (pChEMBL ≥6.5) adds 36, for 57 together. That leaves 61. Coverage is not the same as correctness: DrugCentral's listing of serotonin receptors for amoxicillin is an example. Trofinetide, the only approved Rett drug, remains without a target in all three sources.

Of 1,691 drug-like trials, 1,394 (82.4%) have at least one resolved drug, and 1,210 (71.6%) have one with a mechanism target.

### Repurposing events and routes

Of 461 dated drug-group pairs, 402 (87%) had the drug in a non-NDD trial first. So repurposing is the normal way drugs reach NDD trials, which supports the project's premise.

New repurposing-type pairs with a mechanism target, after each year: 2014: 142. 2016: 113. 2018: 84. 2020: 61. 2022: 43. 2024: 21.

After 2020 by group: ASD 26, Down 7, Fragile X 6, intellectual disability 5, ADHD 4, Rett 4, TSC 3, Tourette 2, others 1 or fewer each.

Most common earlier indications before a drug's first trial in each group:

| Group | Earlier indications |
|---|---|
| ASD | Major depression, schizophrenia, depressive disorder, bipolar disorder, pain, Alzheimer disease |
| ADHD | Major depression, schizophrenia, depressive disorder, bipolar disorder, alcohol dependence, Alzheimer disease |
| Fragile X | Major depression, schizophrenia, Alzheimer disease, bipolar disorder, cognitive impairment, cocaine dependence |
| Tourette | Schizophrenia, bipolar disorder, schizoaffective disorder, Parkinson disease, multiple sclerosis measures, OCD |
| Down | Alzheimer disease, acute lymphoblastic leukaemia, cognitive impairment, breast cancer, lymphoma, prostate cancer |

These are raw frequencies, not adjusted for how common each indication is. Temporal indication flow (model A2) will adjust for that.

## Corrections to the brief

| Brief says | Finding | Consequence |
|---|---|---|
| All-trials XML, over 400k studies | 610,050 studies. XML now redirects to `/api/legacy/public-xml`; JSON v2 is native | Use JSON |
| DisGeNET is free for academics and acceptable | Free tier covers curated data with no full download; commercial use needs a paid licence, even in a free product | Excluded by default |
| OMIM subset is open data | Registration and non-commercial terms per secondary sources; GenCC excludes it for licensing reasons | Excluded |
| DrugCentral is CC BY | CC BY-SA 4.0 | Track share-alike |
| PharmGKB | Merged into ClinPGx; CC BY-SA 4.0 per site footers | Optional |
| Use UMLS for condition matching | Needs a per-person licence with annual reporting | MONDO, registry MeSH, curation; UMLS optional |
| Phase I-III tuples | Drops 28% of NDD drug trials | Keep all phases as attributes |
| Check whether risperidone or known ADHD drugs rank high | Circular unless trial edges and clinical evidence are held out | Leak tests and as-of folds |
| AUC for known indications | Floor of about 0.80 with no disease knowledge | AP and hits@k first |
| Risperidone as an ASD drug | Approved for irritability, not core autism features | Symptom domains |
| Target overlap with ASD genes highlights candidates | Direct overlap is rare, and it predicts entry poorly | Two axes, direction gate |
| No one has integrated CT.gov with biology for NDDs | I found no system with exactly this combination, but ASD and Fragile X network or knowledge-graph work exists, and TxGNN scores 17,080 diseases. I cannot prove absence | Restate novelty narrowly |
| Osei 2025 (LinkedIn); Martorana 2026 | Not found after several searches | Needs a link or DOI before citing |
| Patent risk moderate | The claim as drafted resembles published work such as CTKG | Narrow it with counsel; see the plan |
| *Cancers* as a target journal | Poor fit for an NDD paper | Change the venue |

## Prior art check

This was a targeted check, not a systematic review or a freedom-to-operate search.

**Clinical trials as a graph:**

- [CTKG](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8933553/) (Chen et al., *Sci Rep* 2022): built from AACT, with 1.5M nodes and TransE embeddings. The closest general prior art.
- [Hsieh et al. 2021](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8632883/): COVID-19 graph neural network using trials as silver-standard labels.
- [repoDB](https://pmc.ncbi.nlm.nih.gov/articles/PMC5349249) (Brown and Patel, *Sci Data* 2017): approved and failed pairs from DrugCentral and AACT.
- [CTO](https://arxiv.org/abs/2406.10292) (Gao et al.): weak outcome labels.
- [Abo-Dahab et al. 2026](https://arxiv.org/abs/2603.01537): temporal split on a ChEMBL knowledge graph.

**General repurposing models:**

- [TxGNN](https://zitniklab.hms.harvard.edu/projects/TxGNN/) (Huang et al., *Nat Med* 2024): 17,080 diseases, zero-shot evaluation, path explanations. The natural external comparator.

**NDD-specific:**

- [Koch and Demontis 2022](https://www.frontiersin.org/articles/10.3389/fphar.2022.995439/full): ASD network propagation with Connectivity Map. Does not use trial data.
- [Network-specific core genes for ASD, 2021](https://pubmed.ncbi.nlm.nih.gov/34306572/): co-expression, Connectivity Map and a knowledge graph.
- [Sudhahar et al. 2024](https://ideas.repec.org/a/nat/natcom/v15y2024i1d10.1038_s41467-024-50024-6.html) (Healx, *Nat Commun*): knowledge-graph completion with Fragile X preclinical validation.
- [DREAM-RD](https://www.biorxiv.org/content/10.1101/2020.09.25.311142.full.pdf): Fragile X case study.
- A repository named `asd-repurposing-repo`, describing multi-evidence knowledge-graph learning for ASD with AUROC about 0.894, appeared in search results but now returns 404. No manuscript was found. Treat it as a scoop signal, not as verified prior art.

**Patents seen, at summary level only:** [US11264140B1](https://patents.google.com/patent/US11264140B1/en) (RO5; Google shows "Expired - Fee Related", which is not a legal conclusion) and [EP4243027A1](https://patents.google.com/patent/EP4243027A1/en) (Wipro, pending). Claims were not read.

**What looks distinctive, pending a proper search:** the attention and support separation, as-of evaluation with explicit removal of recycled trial evidence, arm-role and outcome-aware registry evidence for NDDs, and a direction gate per disease.

## Reproducing this

Scripts are in [`scripts/`](scripts/) and captured output in [`results/`](results/). They are throwaway analysis code, kept as evidence and not as a base for production modules. Python 3.12 with `duckdb`, `numpy`, `scipy` and `scikit-learn`.

Keep downloads and scripts in separate directories, and run with `-I -X utf8`.

| Step | Script | Input | Output |
|---|---|---|---|
| 1 | `ctgov_probe.py` | Registry API | NDD studies as JSONL |
| 2 | `ot_assoc.py` | Open Targets GraphQL | `assoc.jsonl` |
| 3 | `ot_schema.py`, `ot_lookup.py`, `ts_check.py` | Open Targets Parquet | Schemas and ID lookup |
| 4 | `ndd_analysis.py` | Steps 1-3 | `probe_results.json`, `ndd_analysis_output.txt` |
| 5 | `mechanism_gap.py` | Step 4, DrugCentral TSV, ChEMBL API | `mechanism_gap.json`, `mechanism_gap_output.txt` |
| 6 | `pilot_backtest.py` | Steps 2-3 | `pilot_results.json`, `pilot_backtest_output.txt` |
| 7 | `support_enrichment.py` | Direct associations | `support_results.json`, `support_enrichment_output.txt` |
| 8 | `pilot_biology.py` | Direct associations, interactions | `biology_results.json`, `pilot_biology_output.txt` |
| 9 | `direction_preview.py` | Direct associations, Gene2Phenotype | `direction_results.json`, `direction_preview_output.txt` |
| 10 | `condition_role_check.py` | Step 1, API metadata | `condition_role_output.txt` |

Each script's usage is in its docstring. Open Targets inputs are under `https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.09/output/`: `clinical_report`, `clinical_indication`, `clinical_target`, `evidence_clinical_precedence`, `drug_molecule`, `drug_mechanism_of_action`, `disease`, `evidence_gene2phenotype`, `association_by_datasource_direct` and `interaction`. Raw downloads are not stored in the repository.

Open Targets is a moving target, so re-running later needs the same release to get the same numbers. Registry data changes daily.
