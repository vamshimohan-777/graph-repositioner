# Clinical-Trials Graph Repositioner: Implementation Plan

**Status:** Draft v1, 2026-11-04. The project stopped that day, so this was never carried out in full. See the [README](../README.md) for why.
**Companions:** [Architecture](ARCHITECTURE.md) and [feasibility evidence](feasibility/README.md).

This plan delivers the system, a paper and a patent decision in 39 weeks. It is built around six gates, and each gate has a numeric pass condition and a defined response if it fails.

## Where this stands

The project stopped on 2026-11-04. The code for every work package through WP4.3 exists, and the whole pipeline ran once on real data, on development windows only. See [the development run](RESULTS_DEV_RUN.md). Running the code does not pass a gate.

| Gate | Status on 2026-11-04 | What it is waiting for |
|---|---|---|
| G0 Scope and people | Open | Clinician advisor, patent counsel and the AACT account |
| G1 Trial evidence | Incomplete | Two annotators on the gold samples, and sign-off on the top Open Targets disagreements |
| G2 Harness | Incomplete | All automated checks pass. Truth tables need adjudication |
| G3 Biology decision | Fail, on development data | Nothing. The fail response applies: ship S-A and S-B, keep network paths as explanation, cancel the GNN. Revisit only if G1 or G2 work changes the evidence |
| G4 Freeze and patent | Not started | A decision on trial text, the tag, the pre-registration and counsel |
| G5, G6 | Not started | The sealed run comes after G4 and has not been opened |

Until G1 and G2 pass, every result from this run is provisional. Two changes from the text below came out of the run. `dev_long_2015_2020` joins the development windows because two-year windows leave too few groups, and it is never pooled with them. And the G2 pilot check now uses the pilot's own definitions, because the role-filtered runs ask a harder question.

## Assumptions

Change any of these and the plan needs re-cutting.

| Assumption | Value |
|---|---|
| Team | 1 full-time researcher-engineer: 195 person-days over 39 weeks |
| Clinical input | One clinician advisor, 2-4 hours a week from week 4, plus 2-3 reviewers in weeks 29-31 |
| Genetics input | A geneticist or the clinician reviews direction of effect, about 3 days in total |
| Legal input | Patent counsel from week 2 for scoping, more around week 26 |
| Compute | The current workstation, plus an optional rented GPU only if Gate 3 passes |
| Start date | Monday 2026-11-09, used only for the chart; holidays not modelled |
| Licence posture | `commercial_safe` by default, because a patent is in scope |

## How this differs from the brief's timeline

| Brief | This plan | Why |
|---|---|---|
| Months 1-2: parse XML | Weeks 3-8: JSON v2, with Open Targets mappings for the global corpus | XML sits on a legacy path, and Open Targets maps 230,989 trials already. The hard work moves to arm roles, condition roles and review |
| Months 3-5: build the graph | Weeks 9-14: graph plus as-of materialiser plus harness | The Open Targets yearly history removes most of the old-release migration work |
| Months 6-7: model | Weeks 15-26, with a stop point at week 22 | The probe shows no clear gain from propagation yet, so that question is settled before more is built |
| Months 8-9: evaluate | Harness in weeks 12-14, sealed run in weeks 27-28 | Models cannot be chosen, and leaks cannot be found, without a harness. Evaluating last would hide problems for 7 months |
| Months 8-9: paper and patent together | Patent decision at week 26, before any disclosure | A public disclosure can destroy patent rights in some jurisdictions, so the order matters |
| "Manually inspect" suggestions | Blinded clinician review with decoys, recruited in week 2 | Reduces confirmation bias, and clinician time needs months of notice |

## Timeline

```mermaid
gantt
    title 39-week plan
    dateFormat YYYY-MM-DD
    axisFormat %b %y
    section Build
    Phase 0 Foundations              :p0, 2026-11-09, 14d
    Phase 1 Trial evidence           :p1, after p0, 42d
    Phase 2 Biology graph harness    :p2, after p1, 42d
    section Models
    Phase 3A Baselines and direct support :p3a, after p2, 56d
    Phase 3B Gated extensions and freeze  :p3b, after p3a, 28d
    section Results
    Phase 4 Sealed evaluation and review  :p4, after p3b, 42d
    Phase 5 Product and paper             :p5, after p4, 49d
    section Gates
    G0 Scope and people     :milestone, g0, 2026-11-20, 0d
    G1 Trial evidence valid :milestone, g1, 2027-01-01, 0d
    G2 Harness trustworthy  :milestone, g2, 2027-02-12, 0d
    G3 Biology decision     :milestone, g3, 2027-04-09, 0d
    G4 Freeze and patent    :milestone, g4, 2027-05-07, 0d
    G5 Sealed results       :milestone, g5, 2027-06-18, 0d
    G6 Release              :milestone, g6, 2027-08-06, 0d
```

| Phase | Weeks | Person-days | Ends with |
|---|---|---|---|
| 0 Foundations | 1-2 | 10 | G0 |
| 1 Trial evidence | 3-8 | 30 | G1 |
| 2 Biology, graph, harness | 9-14 | 30 | G2 |
| 3A Baselines and direct support | 15-22 | 40 | G3 |
| 3B Gated extensions and freeze | 23-26 | 20 | G4 |
| 4 Sealed evaluation and review | 27-32 | 30 | G5 |
| 5 Product and paper | 33-39 | 35 | G6 |

## Research hypotheses

These go into the pre-registration at G4 and are tested once on the sealed windows.

| ID | Hypothesis | Primary test | Probe estimate |
|---|---|---|---|
| H1 | **Separation.** Trial-network signals predict entry, not success. Genetic support predicts success more than entry | E1 and E2 across signals | CF: 0.90 entry, 0.45 approval. Direct support: 0.50 entry, RR 4.3 approval |
| H2 | **Evidence semantics.** Role-filtered and outcome-aware trial edges beat raw co-occurrence | E1 AP, paired bootstrap | Not yet tested |
| H3 | **Cross-talk.** Trial-network CF beats popularity for NDD entry | E1 AP | About 3× at the 2018 cutoff |
| H4 | **Extended support.** Network support enriches success among pairs with no direct support, without literature edges and as-of | E3 top-decile RR | Curated RR 1.27 (CI crosses 1); STRING RR 1.67; neither as-of |
| H5 | **Direction.** Among tested pairs with direct support, concordant direction beats discordant on outcome | E2 stratified | Not yet tested; counts may stay small |

---

## Phase 0: Foundations (weeks 1-2)

| WP | Task | Days | Output | Done when |
|---|---|---|---|---|
| 0.1 | Scaffold the project | 3 | `pyproject.toml`, `uv.lock`, `src/repositioner`, `gr` CLI, ruff, pytest, CI, `GR_DATA_ROOT`, DVC | CI is green and `gr --help` runs in WSL with Python 3.12, with torch and PyKEEN resolved in the lock file |
| 0.2 | Source registry and snapshot tool | 3 | `configs/sources.yaml`, `gr snapshot`, `manifest.json` | Re-running verifies hashes; an out-of-profile source fails the build |
| 0.3 | NDD scope | 1 | `configs/scope_ndd.yaml` | Tier A and B groups resolve to IDs, including the groups with no exact Open Targets name match (coordination disorder, fetal alcohol, speech sound disorder) |
| 0.4 | People and access | 1 | Clinician advisor, patent counsel, AACT account, repo stays private | Names confirmed; you create the AACT account |
| 0.5 | Analysis plan v0 | 2 | `docs/analysis_plan.md` with hypotheses, floors, folds | Reviewed by the clinician advisor |

**G0, end of week 2:** The scope is agreed, a clinician is named, counsel has given initial guidance, and a snapshot of the small sources reproduces from `manifest.json`.
**If it fails:** Without a clinician, keep building, but G1 and G2 become high-risk. Escalate this rather than absorbing it.

---

## Phase 1: Trial evidence (weeks 3-8)

| WP | Task | Days | Output | Done when |
|---|---|---|---|---|
| 1.1 | Registry ingest | 4 | `staged/ctgov/{trial,arm,intervention,condition,dates}.parquet` | Count matches the snapshot's API total; Pandera passes; the fixture subset is checked in |
| 1.2 | Arm roles and study filters | 3 | Arm-role and purpose columns | At least 95% agreement with 200 hand-checked NDD records |
| 1.3 | Drug resolver | 8 | Tiers 1-8, `pharm_entity`, non-drug class, SSSOM output | Tiers run in order and record their method; ambiguous keys go to review; regression tests pass for `ZX008` and methylphenidate forms |
| 1.4 | Condition resolver | 6 | Disease links, condition role, symptom domain | All strict NDD condition strings mapped; regression test for the "autistic disorder" trap |
| 1.5 | Human review | 5 | All 1,303 NDD drug strings reviewed; gold samples | Two annotators on a 500-string NDD-weighted sample and a 300-string global sample; agreement reported |
| 1.6 | Outcome signal | 4 | Outcome column from stop reasons, posted results and CTO | Hand-checked on 200 trials; `COMPLETED` never maps to positive |

**LLM use in 1.3:** Cover only strings left unresolved after the dictionaries, through the Message Batches API with structured outputs. Cache every raw response. Default model is `claude-opus-5-5`. At the 340 unresolved NDD strings the cost is low single-digit dollars at batch rates. Using a cheaper model on the much larger global tail is your call, and should be checked on the gold sample first. It needs an Anthropic API key, which you would provide.

**G1, end of week 8:**

| Measure | Pass |
|---|---|
| Drug mapping precision on the NDD sample | ≥97% |
| Drug mapping recall on the NDD sample | ≥90% (probe baseline before curation: 82.6% coverage, precision unknown) |
| Drug mapping precision on the global sample | ≥95% |
| Condition mapping precision on NDD strings | ≥97% |
| Arm-role agreement | ≥95% |
| Disagreements with Open Targets `clinical_report` | Top 50 explained |

**If it fails:** Allow up to 2 extra weeks of curation, taken from the Phase 3B text work. For the global corpus, fall back to Open Targets mappings and report the measured error.

---

## Phase 2: Biology, graph and harness (weeks 9-14)

| WP | Task | Days | Output | Done when |
|---|---|---|---|---|
| 2.1 | Gene-disease layer | 6 | Seed tables, recomputed clean scores, as-of reconstruction | Recomputed overall score matches published to within 1e-3 on all groups; history validated against the real 22.11 and 23.12 releases on a sample |
| 2.2 | Target layer | 4 | Tiers T1-T3, action sign, as-of mechanisms | Coverage report reproduces probe figures; older mechanism layouts handled or formally dropped |
| 2.3 | Networks and ontologies | 3 | STRING physical (experimental and database channels), IntAct, Reactome, SIGNOR, HPO, MONDO | Hub statistics reported; text-mining channels absent |
| 2.4 | Ledger and materialiser | 6 | `ledger/edges.parquet`, `gr graph build` | Same inputs give the same hash; a support-axis build refuses trial-derived edges |
| 2.5 | Truth tables | 4 | `curation/ndd_truth.csv`, global label rules | Every NDD T1, T2 and N1 row has a citation and adjudicator. Probe errors (oxytocin, altropane, dasotraline and others) are corrected |
| 2.6 | Evaluation harness | 7 | `gr eval`, folds, metrics, nulls, L1-L10, reports | See G2 |

**Curating N1 (failed) rows:** Start with oxytocin ([confirmed](https://escholarship.org/uc/item/3t5731hc)). The curator then checks bumetanide, balovaptan, arbaclofen, mavoglurant and basimglurant, each with a citation.

**G2, end of week 14:**

| Check | Pass |
|---|---|
| Leak tests L1-L10 | All pass |
| Planted leak | Detected |
| Shuffled labels | AUROC 0.50 ±0.02 |
| Popularity and CF on development windows | Within ±0.03 AUROC of the pilot's comparable runs, with any difference explained |
| Direct genetic support, development cohort | RR within the pilot's confidence range (about 2.7-6.4), or the difference explained |
| Open Targets overall score with clinical evidence | Runs as a positive control and is flagged by the leak audit |
| Truth tables | Adjudicated |

**If it fails:** Nothing proceeds to modelling. A harness that cannot be trusted makes every later result worthless. Take the time from Phase 3B.

---

## Phase 3A: Baselines and direct support (weeks 15-22)

| WP | Task | Days | Output | Done when |
|---|---|---|---|---|
| 3.1 | Attention models A0-A2 | 6 | Popularity, CF, temporal indication flow | Reported on development windows only |
| 3.2 | Evidence-semantics ablation (H2) | 4 | Raw vs role-filtered vs outcome-aware trial edges | Result recorded, including a null result |
| 3.3 | Direction curation | 8 | `curation/gene_direction.csv` for about 170 druggable seed genes, per disease group | Each row has mechanism and citation; geneticist has reviewed a sample |
| 3.4 | Support models S0-S3 | 10 | Direct, direction-gated, proximity, diffusion | Runs on all Tier A groups; small-seed handling implemented and flagged |
| 3.5 | Embedding models A3 and S4 | 8 | PyKEEN on trial-only and trial-free graphs | Ablations show how much each layer contributes |
| | Buffer | 4 | | |

**G3, end of week 22: is biology beyond direct evidence real?** Test on development cohorts only, as-of, with a network free of literature edges. The best of S2-S4 passes if **either** holds:

| Criterion | Pass |
|---|---|
| Coverage | Among pairs with no direct support, top-decile RR ≥1.5 with the lower CI bound above 1 |
| Discrimination | Within-disease AUROC gain ≥0.03 over direct support, with a paired-bootstrap CI excluding 0 |

| Result | Consequence |
|---|---|
| **Pass** | S-C tier ships as a scored hypothesis tier. WP3.7 (GNN) is unlocked if it also has a credible path to improvement |
| **Fail** | Stop support-model development. Ship S-A and S-B only, with network paths as explanation and not as a score. Cancel the GNN and move the time to review and paper. The paper leads with H1, the leak audit and the curated direct-candidate list |

**Failure here still gives a publishable result**, because honest evidence that network propagation does not extend beyond direct genetic support in NDDs is useful in itself. It should not be treated as a project failure.

---

## Phase 3B: Gated extensions and freeze (weeks 23-26)

| WP | Task | Days | Output | Done when |
|---|---|---|---|---|
| 3.6 | Trial text features | 6 | Structured extraction first, then embeddings | Kept only if ablation shows gain on development windows |
| 3.7 | GNN (S5), **only if G3 passes** | 8 | R-GCN or HGT with neighbour sampling | Beats best simpler support model on development data, or is dropped |
| 3.8 | Support fusion (S6) | 4 | LightGBM ranker across global tested pairs, grouped by disease area | NDD groups excluded from training; feature importances reviewed |
| 3.9 | Freeze | 2 | Tagged commit, configs, pre-registration | See G4 |

**G4, end of week 26:**

- All model code and configs are tagged, and no further tuning is allowed.
- The pre-registration is filed, for example on OSF. It discloses that the probe touched post-2020 data for planning.
- **The patent decision is made with counsel. If filing, the provisional goes in before any preprint, poster or public repository.** Filing the pre-registration publicly counts as disclosure too, so use an embargo or file the patent first.

**If it fails:** Any tuning after this point must be disclosed in the paper as a deviation.

---

## Phase 4: Sealed evaluation and review (weeks 27-32)

| WP | Task | Days | Output | Done when |
|---|---|---|---|---|
| 4.1 | Sealed run | 4 | `gr eval --unseal` once, full report | Access log shows a single run |
| 4.2 | Robustness | 5 | Frozen gene lists, network swap, `academic` profile, drug-class holdouts | Reported alongside primary results |
| 4.3 | Overlay and cards | 8 | Translational flags, evidence cards | Every candidate has a complete card; wrong-direction drugs appear only on the caution list |
| 4.4 | Blinded clinician review | 6 (over 3 calendar weeks) | Ratings of top candidates mixed with decoys | 2-3 reviewers finished; agreement reported |
| 4.5 | Interpretation | 7 | Failure analysis, candidate list, draft figures | H1-H5 each has a stated result |

**G5, end of week 32:** Results are reported against every hypothesis, including those that failed, and review is finished. Decide the paper's main claim from what was actually found.

---

## Phase 5: Product and paper (weeks 33-39)

| WP | Task | Days | Output | Done when |
|---|---|---|---|---|
| 5.1 | Release and API | 6 | `gr release build`, FastAPI, attributions, registry processing date | Contract tests pass; `/v1/meta` shows data dates and licences |
| 5.2 | UI | 5 | Streamlit with two-axis view, filters, cards, disclaimers | Clinician advisor completes the three core queries unaided |
| 5.3 | Paper | 14 | Manuscript, figures, supplement | Co-author review complete, submission ready |
| 5.4 | Reproducibility | 5 | Docker image, one-command fixture rebuild, data manifest | Clean machine rebuilds the fixture release |
| 5.5 | Publication step | 2 | Preprint and code-release decision | Only after the patent position is settled; licence obligations reviewed |
| | Buffer | 3 | | |

**G6, end of week 39:** Release tagged, paper submitted, and patent path decided.

---

## Paper track

**Lead claim, if H1 holds:** registry structure and human genetics answer different questions, so repurposing tools should report them separately. That is a stronger and more defensible angle than "we applied a graph model to NDDs".

**Supporting contributions:**

- A leak audit showing how far standard NDD repurposing evaluations can be inflated.
- A role-aware, outcome-aware registry evidence layer.
- A direction-checked NDD candidate list with blinded clinician review.

**Venues:** *npj Digital Medicine*, *Journal of Biomedical Informatics* and *JAMIA* suit the methods angle. *Translational Psychiatry* or *Molecular Autism* suit a stronger NDD focus. *Cancers*, named in the brief, is not a good fit for an NDD paper.

**Before writing, fix the citations in the brief.** I could not find Osei 2025 or Martorana 2026 after several searches. Please supply a link or DOI, or they should not be cited. Add the prior art listed in the [evidence memo](feasibility/README.md#prior-art-check).

## Patent track

*Engineering view, not legal advice. Counsel decides.*

**The claim in the brief is unlikely to be novel as drafted.** "Extracting drug-condition pairs from trial entries; connecting drugs to disease or gene nodes via a biomedical graph; inferring candidate links" closely resembles published work such as [CTKG (2022)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8933553/). Filings near this area include [US11264140B1](https://patents.google.com/patent/US11264140B1/en) and [EP4243027A1](https://patents.google.com/patent/EP4243027A1/en). I checked these only at summary level, and this was not a freedom-to-operate search.

**Features more likely to carry weight, for counsel to assess:**

- As-of graph construction that excludes trial-derived evidence from the biological layer through tagged leakage classes.
- Arm-role and outcome-aware registry evidence.
- Two-axis output separating attention from support.
- A direction-of-effect gate combining per-disease allelic mechanism with drug action.

**Constraints:**

- ClinicalTrials.gov [terms](https://clinicaltrials.gov/about-site/terms-conditions) bar asserting proprietary rights in its data, so claims must target the method.
- US subject-matter eligibility is a real risk for data-processing claims.
- Disclosure timing differs by jurisdiction, and some have no grace period.

**Disclosure rule until G4:** The repository stays private, with no preprint, poster, public talk or public pre-registration. The repository was not publicly visible on 2026-11-04. These documents describe the potentially claimable method, so please confirm that before pushing them anywhere public.

---

## Risks

| ID | Risk | Likelihood | Impact | Response |
|---|---|---|---|---|
| R1 | Support beyond direct evidence is not real | High | High | Gate 3 tests it early, and the fail path is already planned |
| R2 | NDD truth is too small for firm per-disease claims | Certain | Medium | Confirm on pooled and neuro-psychiatric data; per-disease results are descriptive |
| R3 | Few direction-concordant direct candidates remain (22 across groups so far) | High | Medium | Curate direction for all druggable seeds. A short, well-checked list is an acceptable output |
| R4 | Registry cannot say whether a trial succeeded | High | Medium | Curated outcomes, posted results and CTO; `COMPLETED` stays unknown |
| R5 | Patent is not obtainable | High | Medium | Treat as a stretch goal; early counsel; the paper does not depend on it |
| R6 | Resolver errors bias results quietly | Medium | High | Full NDD review, gold samples, regression tests, cross-check against Open Targets |
| R7 | Licence blocks a commercial route | Medium | High | Profiles, licence ledger, counsel review before distribution. Share-alike sources need particular attention |
| R8 | Clinician time is unavailable | Medium | High | Recruit in week 2; schedule review months ahead; have a second reviewer candidate |
| R9 | Scooped | Medium | Medium | A search result described an ASD knowledge-graph manuscript (repository now 404). Monitor monthly; preprint soon after patent decision |
| R10 | History dates do not reflect when evidence became knowable | Medium | Medium | Validate against real old releases in WP2.1; exclude undated evidence; report sensitivity |
| R11 | Outputs get read as treatment advice | Low | High | No patient input, disclaimers on every view, caution list, reviewed wording |
| R12 | Data schema changes between releases | Medium | Low | Pin releases and isolate each source behind an adapter |
| R13 | Disk runs out (72 GB free) | Medium | Low | Extract and delete large archives; an external SSD is cheap insurance |

---

## First two weeks

1. Scaffold with `uv` in WSL on Python 3.12, and pin dependencies.
2. Implement `gr snapshot` and pin the versions in [architecture section 4](ARCHITECTURE.md#4-data-sources).
3. Port the probe's drug-like filter and arm-role logic into tested modules, and add the "autistic disorder" regression first.
4. Build the fixture dataset: about 1,000 real NDD and neighbouring trials.
5. Write `configs/scope_ndd.yaml` and resolve the groups that have no exact ID.
6. Draft `docs/analysis_plan.md` from this plan.
7. Line up the people: clinician advisor and patent counsel.

## Definition of done

- A clean machine can rebuild the fixture release with one command, and the full release from pinned sources.
- Every number in the paper traces to a tagged run, a data manifest and a config.
- All leak tests pass on the released models.
- Every candidate has a card with trials, biology, direction, flags, provenance and a disclaimer.
- Registry attribution, processing date and modifications are shown wherever data is published.
- Results are reported for all pre-registered hypotheses, including negative ones.
