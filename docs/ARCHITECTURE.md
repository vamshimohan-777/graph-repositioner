# Clinical-Trials Graph Repositioner: Architecture

**Status:** Draft v1, 2026-11-04. The project stopped that day, so this was never carried out in full. See the [README](../README.md) for why.
**Companions:** [Implementation plan](IMPLEMENTATION_PLAN.md) and [feasibility evidence](feasibility/README.md).

This is a research tool for generating hypotheses. It takes no patient data and makes no treatment recommendations.

Every number marked *measured* comes from the feasibility probe, run on Open Targets 26.09 and ClinicalTrials.gov data dated 2026-11-03. Treat those numbers as planning estimates, not results. Their limits are listed in the [evidence memo](feasibility/README.md#how-far-to-trust-these-numbers).

Terms used throughout:

- **As-of:** built only from what was public by a given date.
- **AP:** average precision.
- **CF:** collaborative filtering.
- **RR:** risk ratio.
- **NDD:** neurodevelopmental disorder.

---

## 1. What the system does

The input is an NDD, a drug, or a drug-NDD pair. The output is a list of repurposing hypotheses, each with the trials, biology and safety flags behind it.

Each candidate gets two separate readings rather than one score:

| Axis | Question it answers | Main inputs |
|---|---|---|
| **Attention** | How likely is this pair to be tried, given where similar drugs and conditions have gone? | Trial network |
| **Support** | Is there evidence, independent of trial activity, that this pair could work? | Human genetics, mechanism, direction of effect |

The target output is **high support with low attention**: plausible ideas that the field's usual routes would not reach.

| | Low attention | High attention |
|---|---|---|
| **High support** | **Priority: under-explored** | Already in play: check trial status and results |
| **Low support** | Deprioritise | Crowded: a popular route with little biological backing |

Two groups sit outside the grid:

- **Discordant direction:** the drug pushes the gene the wrong way. These go on a caution list.
- **Not assessable:** the drug has no known human target. These are shown separately and are not treated as low support.

### Why two axes

The original brief assumes a single graph score. The probe shows that trial entry and clinical success are different prediction problems:

| Signal | Predicts trial entry: macro AUROC, as-of 2018, 7 NDD groups, 90 new pairs | Predicts approval among tested repurposing pairs: neuro and psychiatric, first trial 2005-2015, n=2,143 |
|---|---|---|
| Drug popularity | 0.78 | AUROC 0.35 |
| Trial-network similarity (CF) | **0.90** | AUROC 0.45 |
| Direct genetic support on the drug's target | 0.50 | **RR 4.3** (95% CI 2.9-6.4), AUROC 0.58 |
| Network propagation from disease genes | 0.64-0.70 | No gain over direct support (within-disease AUROC 0.55 vs 0.55, all start years) |

Trial-network structure predicts what gets tried but not what works. Genetic support does the reverse, which agrees in direction with the published 2.6-fold estimate ([Minikel 2024](https://doi.org/10.1038/s41586-024-07316-0)). Blending the two by rank sum lowered entry AP from 0.058 to 0.020 at the 2018 cutoff, so the system keeps them apart. That blend used a biology score from the current release.

---

## 2. Design rules

Every module follows these rules, and each one comes from a measured problem.

1. **As-of by construction.** A graph is a pure function of `(snapshots, as_of, holdout, licence_profile)`. A fold is rebuilt from that function, never made by masking a shared graph. The curated ASD gene set grew from 25 genes in 2016 to 199 in 2026, so using today's list in a 2016 backtest is a leak.
2. **Trial information never enters the biology layer.** Open Targets includes a `clinical_precedence` source in its gene-disease scores. Scoring each drug by its best target, risperidone ranks joint 1st of 4,178 drugs for ASD with that source and 122nd without it. Everolimus for tuberous sclerosis (TSC) moves from joint 1st to 1,746th. In Fragile X, removing that source cuts the score by more than half for 89 of the top 100 "associated" genes.
3. **Evidence keeps its meaning.** A trial edge does not mean a drug works, or even that it was the drug under test. 18.6% of drug mentions in NDD trials are comparator-only. At most 25 of 1,622 NDD drug trials checked carry an explicit negative or safety stop reason.
4. **Every model must beat a named floor.** A disease-blind popularity score reaches mean AUROC 0.80 against approved indications across 401 diseases, with the evaluated disease's own trials removed. In the temporal backtest it reaches 0.91 for ASD at the 2018 cutoff.
5. **Direction of effect is a gate.** Across 2,024 untried direct-target candidates, direction could be determined for 166, and 144 of those (87%) point the wrong way. Examples are MAO inhibitors where MAOA loss of function is the disease mechanism, and NMDA antagonists for GRIN2B loss of function.
6. **Reuse harmonised data and own what differs.** Open Targets already maps 230,989 registry trials to drug and disease IDs and covers 95.9% of NDD drug trials. It lacks arm roles and registry posting dates, so those are built here.
7. **Licences are data.** Each source carries a licence tag, and the build fails if a source falls outside the active profile.
8. **Batch scoring, read-only serving.** Scores are computed ahead of time, so no model runs in the request path.

---

## 3. System overview

```mermaid
flowchart TD
    subgraph SRC["Pinned, licence-tagged sources"]
        CT["ClinicalTrials.gov JSON v2"]
        OT["Open Targets 26.09"]
        CH["ChEMBL, DrugCentral"]
        NW["STRING, IntAct, Reactome, SIGNOR"]
        ON["MONDO, HPO, GenCC, SysNDD"]
        SF["openFDA labels and warnings"]
    end

    subgraph EV["Evidence layer"]
        ING["Snapshot and ingest"]
        RES["Entity resolution"]
        TRL["Trial evidence: role, stage, outcome, population"]
        BIO["Biology: genes, targets, networks, direction"]
        LED[("Evidence ledger: valid_from and leakage_class on every edge")]
    end

    CUR["Curation files in git: mappings, direction, truth tables"]

    subgraph MOD["Graph and scoring"]
        MAT["As-of graph materialiser: as_of, holdout, licence profile"]
        ATT["Attention scorers: trial-derived edges allowed"]
        SUP["Support scorers: trial-derived edges forbidden"]
    end

    subgraph OUT["Decision support"]
        OVL["Overlay: direction, paediatric, CNS, safety"]
        CARD["Evidence cards and two-axis ranking"]
        REL[("Release bundle: DuckDB and JSON")]
        API["FastAPI and Streamlit"]
    end

    EVAL["Evaluation harness: folds, floors, leak tests, sealed windows"]

    SRC --> ING --> RES
    RES --> TRL --> LED
    RES --> BIO --> LED
    CUR --> RES
    CUR --> BIO
    LED --> MAT
    MAT --> ATT
    MAT --> SUP
    ATT --> EVAL
    SUP --> EVAL
    CUR -. "truth tables: evaluation only, never features" .-> EVAL
    ATT --> OVL
    SUP --> OVL
    OVL --> CARD --> REL --> API
```

| Layer | Responsibility | Main output |
|---|---|---|
| Snapshot and ingest | Download pinned versions, hash them, parse to typed tables | `raw/`, `staged/`, `manifest.json` |
| Entity resolution | Map free-text drugs and conditions to canonical IDs, with human review | SSSOM mapping tables |
| Evidence | Turn trials and biology into one provenance-carrying edge ledger | `ledger/edges.parquet` |
| Materialiser | Build a leak-safe graph for a given date, holdout and licence profile | `GraphBundle` |
| Scorers | Compute attention and support through one shared interface | Tidy score tables |
| Evaluation | Compare scorers against floors and enforce leak tests | Metric reports, gate decisions |
| Overlay and cards | Add direction and translational flags, and assemble explanations | Candidate cards |
| Release and serving | Publish a versioned read-only bundle | API and UI |

---

## 4. Data sources

Versions and terms were checked on 2026-11-04. This is an engineering summary, not legal advice. Have counsel review it before any commercial use.

### Core (`commercial_safe` profile, the default)

| Source | Role | Version | Terms as checked |
|---|---|---|---|
| [ClinicalTrials.gov](https://clinicaltrials.gov/data-api/api) | Primary trial record | API 2.0.5, 610,050 studies | Free. Publications must attribute the source, show the processing date, describe modifications, and assert no proprietary rights in the data |
| [Open Targets Platform](https://platform-docs.opentargets.org/licence) | Gene-disease scores with yearly history, trial mapping, mechanisms, networks, safety | 26.09 | CC0, with source-specific conditions: PanelApp, Cancer Gene Census and Project Score are listed under "commercial use for Open Targets", so check them separately |
| [ChEMBL](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/) | Drug hierarchy, synonyms, mechanisms, potency | 37 (May 2026) | CC BY-SA 3.0, so share-alike applies |
| [DrugCentral](https://drugcentral.org/download) | Extra targets, label cross-check | "2027 update", dump 2026-09-25 | CC BY-SA 4.0 |
| [STRING](https://string-db.org/cgi/access) | Protein network, physical channels only | 12.5 (older versions downloadable) | CC BY 4.0 |
| [Reactome](https://reactome.org/license) | Pathways | Current release | CC0 for data |
| [MONDO](https://obofoundry.org/ontology/mondo.html) | Disease ontology and SSSOM mappings | Current release | CC BY 4.0 |
| [HPO](https://human-phenotype-ontology.github.io/license.html) | Phenotypes and symptom domains | Current release | Free. Cite it, show the version, do not alter the files, and acknowledge it in products. Commercial use is not addressed separately |
| [GenCC](https://thegencc.org/faq) | Gene-disease validity | Current release | CC0. Excludes OMIM data |
| [SysNDD](https://github.com/berntpopp/sysndd) | NDD gene curation | Current release | CC BY 4.0 for data, per its README |
| [openFDA](https://open.fda.gov/license/) | Labels, paediatric sections, adverse events | Current release | CC0; must not imply FDA endorsement |

### Optional or benchmark only

| Source | Use | Status |
|---|---|---|
| [CTO outcome labels](https://arxiv.org/abs/2406.10292) | Weak trial-outcome labels, reported F1 of 91-94 | Check the licence before use |
| [repoDB](https://pmc.ncbi.nlm.nih.gov/articles/PMC5349249) | Benchmark with failed pairs (6,677 approved, 4,123 failed) | Static since 2017; check the licence |
| [TxGNN](https://zitniklab.hms.harvard.edu/projects/TxGNN/) | External comparator | Check availability and terms of its predictions |
| [AACT](https://aact.ctti-clinicaltrials.org/) | Historical registry snapshots, to validate as-of status | Account required; archive depth not yet verified |
| ClinPGx (formerly PharmGKB) | Pharmacogenomics overlay | CC BY-SA 4.0 per site footers; not required |
| UMLS and RxNorm | Extra synonyms | Free individual licence with annual report; not required |

### Excluded from the default build

| Source | Why | Allowed use |
|---|---|---|
| [DisGeNET](https://support.disgenet.com/support/solutions/articles/202000087487-do-i-need-a-commercial-license-can-i-use-disgenet-data-in-my-product-) | Free academic tier is curated data only, with no full download. Commercial use, even in a free product, needs a paid licence | `academic` sensitivity run |
| OMIM | Registration and non-commercial terms per secondary sources; GenCC excludes it for licensing reasons. Confirm directly at omim.org | Not used |
| [SFARI Gene](https://gene.sfari.org/about-gene-scoring/) | "All rights reserved"; terms not confirmed. It is the de facto ASD standard, so it is valuable for comparison | `academic` sensitivity run until cleared |
| BrainSpan | Allen Institute terms appear to need written permission for commercial use (secondary source) | `academic` extension |

Sensitivity sources load through `repositioner.ingest.sensitivity`, and `gr eval --task robustness` reports what they change. Published gene lists live in `curation/frozen_gene_lists`, with dates in `configs/gene_sets.yaml`, and reach a graph only when a run names them. They act as frozen, dated ASD and ADHD gene sets:

- [Fu 2022](https://doi.org/10.1038/s41588-022-01104-0): 72 ASD genes at FDR ≤0.001, 185 at FDR ≤0.05.
- [Satterstrom 2020](https://doi.org/10.1016/j.cell.2019.12.036): 102 ASD genes at FDR ≤0.1.
- [Demontis 2023](https://research.monash.edu/en/publications/genome-wide-analyses-of-adhd-identify-27-risk-loci-refine-the-gen/): 27 ADHD loci, 76 candidate genes.

### NDD scope

Scope is configuration, in `configs/scope_ndd.yaml`. Counts are measured drug-like interventional trials, using strict condition matching.

| Tier | Groups (trials) | Treatment |
|---|---|---|
| **A: evaluated and scored** | ADHD (679), ASD (446), Tourette and tics (82), Down (73), Fragile X (72), Prader-Willi (71), TSC (62), Rett (47), Dravet (44), Lennox-Gastaut (43), Angelman (26) | Per-group metrics, reported descriptively where counts are small |
| **B: scored only** | Intellectual disability and developmental delay (70), learning disorders (25), 22q11 (19), Phelan-McDermid (12), language (9), CDKL5 (7), fetal alcohol (7), Williams (6), coordination disorder (1) | Too few trials, or too heterogeneous, for per-group metrics |

Disease IDs used by Open Targets, verified by lookup:

| Group | ID | Group | ID |
|---|---|---|---|
| ASD | `MONDO_0005258` | TSC | `MONDO_0001734` |
| Autism (separate ID) | `MONDO_0005260` | Dravet | `MONDO_0100135` |
| ADHD | `MONDO_0007743` | Lennox-Gastaut | `MONDO_0016532` |
| Tourette | `MONDO_0007661` | CDKL5 | `MONDO_0100039` |
| Fragile X | `MONDO_0010383` | 22q11.2 deletion | `MONDO_0018923` |
| Rett | `MONDO_0010726` | Williams | `MONDO_0008678` |
| Angelman | `MONDO_0007113` | Intellectual disability | `HP_0001249` |
| Phelan-McDermid | `MONDO_0011652` | Global developmental delay | `HP_0001263` |
| Prader-Willi | `MONDO_0008300` | Dyslexia | `MONDO_0005489` |
| Down | `MONDO_0008608` | NDD branch | `MONDO_0700092` |

Trial condition does not always mean treatment target. These measurements cover drug-like trials in each group:

- **Seizures dominate some groups.** Seizures or spasms appear in the title or primary outcome of 74% of Lennox-Gastaut trials and 61% of Dravet trials.
- **Oncology appears in others.** 10% of Down syndrome trials and 8% of TSC trials list a cancer condition, for example acute lymphoblastic leukaemia alongside Down syndrome.
- **Many trials list several conditions.** The share ranges from 9% in Rett to 66% in TSC, and is 36% in ASD.
- **Approval is often domain-specific.** Risperidone's ASD approval covers irritability, not core autism features.

So the model records a **condition role** (target, population or comorbidity) and a **symptom domain** for each trial. Framing results by symptom domain is also more clinically accurate, and it fits autistic people's concerns about "cure" language.

---

## 5. Data model

### Nodes

| Node | Canonical ID | Source | Measured scale |
|---|---|---|---|
| Drug | ChEMBL parent ID, plus a `pharm_entity` key (first InChIKey block) | Open Targets, ChEMBL | 17,380 parents; 4,178 with a mechanism target |
| Disease | MONDO, EFO or HP ID as used by Open Targets | Open Targets, MONDO | 45,896 |
| Gene | Ensembl gene ID | Open Targets | About 16,000 in each tested network |
| Trial | NCT ID | ClinicalTrials.gov | 465,517 interventional |
| Pathway | Reactome stable ID | Reactome | To be measured |
| Phenotype | HPO term | HPO | To be measured |

**Drug identity has three levels:**

- `mention`: the raw string.
- `parent`: the ChEMBL parent, which merges salts.
- `pharm_entity`: the stereo-collapsed form.

Scoring and holdouts use `pharm_entity`; display uses `parent`. The largest disagreements between the naive resolver and Open Targets were exactly these cases, such as methylphenidate and dexmethylphenidate, or amphetamine and dextroamphetamine.

### Edges

| Edge | Key attributes | Source | Leakage class | As-of basis |
|---|---|---|---|---|
| trial `tests` drug | arm role | Registry + resolver | `trial_derived` | First posted |
| trial `studies` disease | condition role, symptom domain | Registry + resolver | `trial_derived` | First posted |
| drug `evidence_for` disease | best stage, trial counts by role and outcome, paediatric count | Derived per fold | `trial_derived` | Event dates |
| drug `acts_on` gene | action sign, tier, potency | ChEMBL, DrugCentral | `independent` | Release date |
| gene `associated_with` disease | source, score, loss or gain of function | Open Targets history, GenCC, SysNDD | `independent` | Year in history; undated evidence excluded from folds |
| gene `interacts_with` gene | channel, score | STRING physical, IntAct, Reactome, SIGNOR | `independent` | Release version |
| gene `member_of` pathway | | Reactome | `independent` | Release |
| disease `has_phenotype` term | | HPO | `independent` | Release |
| disease `is_a` disease | | MONDO | `structure` | Current release |
| drug `similar_to` drug | Tanimoto similarity | RDKit | `independent` | n/a |
| drug `truth_for` disease and domain | tier, citation, date first known | Curated | `label`: never a feature | Date first known |

### Evidence ledger schema

```text
edge_id           stable hash of the fields below
subject_id        canonical ID
predicate         edge type
object_id         canonical ID
sign              -1, 0, +1 or null
weight            source-native score, unmodified
attrs             struct of edge-specific attributes
source            source name
source_version    pinned version
evidence_id       NCT ID, PMID or URL
valid_from        date the evidence became public
valid_from_basis  first_posted | publication_year | release_date | undated
leakage_class     independent | trial_derived | structure | label
licence_tag       key into configs/sources.yaml
```

Scores are never overwritten or merged on ingest, so a fold can always be rebuilt and every number traced to its source.

---

## 6. Modules

### 6.1 Snapshot and ingest (`repositioner.ingest`)

Each source has a downloader and a parser. The downloader records URL, version, SHA-256, retrieval time and licence in `manifest.json`. Parsers output typed Parquet validated with Pandera.

**Primary trial source: the JSON bulk file**, from `https://clinicaltrials.gov/api/v2/studies/download?format=json.zip`. Records sit in per-study files, for example `35/NCT06463535.json`. The XML named in the brief still resolves, but only through a redirect to `/api/legacy/public-xml`, so it is not used.

Fields used, confirmed against the API metadata:

| Purpose | JSON path |
|---|---|
| Arm types | `protocolSection.armsInterventionsModule.armGroups[].type` |
| Interventions | `protocolSection.armsInterventionsModule.interventions[].{type,name,otherNames,armGroupLabels}` |
| Conditions | `protocolSection.conditionsModule.{conditions,keywords}` |
| Registry MeSH | `derivedSection.{conditionBrowseModule,interventionBrowseModule}.meshes` |
| Phase, purpose | `protocolSection.designModule.phases`, `.designInfo.primaryPurpose` |
| Status | `protocolSection.statusModule.{overallStatus,whyStopped}` |
| Dates | `protocolSection.statusModule.{studyFirstPostDateStruct,startDateStruct,resultsFirstPostDateStruct,lastUpdatePostDateStruct}` |
| Age | `protocolSection.eligibilityModule.{stdAges,minimumAge,maximumAge}` |
| Results | `resultsSection.outcomeMeasuresModule.outcomeMeasures[].analyses[].pValue`, `resultsSection.adverseEventsModule.seriousEvents` |

**Do not use registry search hits as a cohort.** `query.cond` matches MeSH ancestors. It returned 2,874 hits for intellectual disability and developmental delay, against 452 strict condition matches.

### 6.2 Entity resolution (`repositioner.resolve`)

**Drugs** go through a cascade. Each mapping records its tier and is stored in SSSOM format. Measured coverage on 2,202 NDD drug mentions, using only tiers 1-5 with an Open Targets dictionary:

| Tier | Method | Share of mentions |
|---|---|---|
| 1 | Exact dictionary match (names, synonyms, trade names) | 54.1% |
| 2 | Cleaned match (dose, form and salt removed) | 15.9% |
| 3 | Combination split | 3.7% |
| 4 | `otherNames` field | 5.0% |
| 5 | Registry MeSH, only if it gives a single drug | 3.7% |
| 6 | Research-code forms in the dictionary, then optional PubChem synonyms | Built after the probe |
| 7 | Drug names read from the mention's own words, longest first, with everyday words excluded | Built after the probe |
| 8 | LLM adjudication with retrieved candidates, optional | Built, not yet run |
| 9 | Manual override in `curation/`, which always wins | Built |
| | **Unresolved after tiers 1-5** | **17.4%** |

Shares on the full registry are in [the development run](RESULTS_DEV_RUN.md).

A preferred name goes to its own drug, whatever other records list as synonyms. Open Targets 26.09 lists "cisplatin" under carboplatin and platinum, and "metformin" under rosiglitazone. Without this rule the most-trialled drugs in the registry look ambiguous.

Rules that follow from what the probe found:

- **Ambiguous keys are never auto-linked.** The dictionary had 2,435 of them.
- **Non-drugs get their own class.** Stem cells, microbiota transplants, "blood samples" and "whole-exome sequencing" all appeared under drug-like intervention types.
- **Code names get a dedicated tier.** Many unresolved strings are research codes, and some hide approved drugs: ZX008 is fenfluramine.
- **NDD strings are reviewed by hand.** There are only 1,303 unique strings, so full review is affordable. Elsewhere, Open Targets mappings are used and checked by sampling.

**Conditions** map through registry MeSH, then MONDO SSSOM mappings and Open Targets cross-references, then synonyms, then manual review. Regression tests guard known failures. The probe's own first regex matched `tic disorder` inside "autis**tic disorder**", which inflated Tourette from 216 trials to 1,074.

**LLM adjudication** covers only what the deterministic tiers cannot resolve:

- It uses the Message Batches API and structured outputs, with `claude-opus-5-5` as the default.
- Current API versions reject `temperature`, so reproducibility comes from caching each raw response by model, prompt hash and input hash.
- Its output always carries `method=llm`, is reviewed for NDD strings, and is never used as a gold standard.

### 6.3 Trial evidence (`repositioner.trials`)

Each trial-drug-condition record keeps these attributes separately:

| Attribute | Values | Rule |
|---|---|---|
| Arm role | `experimental`, `comparator`, `other`, `unknown` | Experimental if in any EXPERIMENTAL arm; comparator if only in comparator, placebo, sham or no-intervention arms |
| Purpose | Registry value | TREATMENT, PREVENTION and SUPPORTIVE_CARE feed the graph. Diagnostic and basic-science trials are stored but excluded (106 NDD trials) |
| Stage | All phases, including Phase 4 and N/A | Never filtered at ingest. The brief's "Phase I-III" would drop 28% of NDD drug trials, and off-label testing often appears as Phase 4 |
| Intervention type | DRUG, BIOLOGICAL, GENETIC, COMBINATION_PRODUCT | Supplements sit behind a flag. Supplement-only trials equal about 15% of the drug-like count in ASD and 10% in ADHD |
| Outcome signal | `positive`, `negative`, `safety_stop`, `administrative_stop`, `unknown` | See below |
| Population | Includes children, age range | From `stdAges` and age bounds |
| Condition role, symptom domain | See section 4 | Curated for NDD trials |

**`COMPLETED` means `unknown`, not positive.** Outcome comes from five sources, in order of trust:

1. A curated NDD failure and success list with citations.
2. Posted primary-outcome analyses, where they exist.
3. CTO weak labels.
4. Open Targets stop-reason categories.
5. Our own reading of `whyStopped`, for a stopped trial that Open Targets leaves uncategorised. It handles negation, such as "not due to safety", and `gr evidence text` measures its agreement with Open Targets' categories.

Stop reasons alone are too thin. On NDD trials, the two largest categories are enrolment and business reasons (50 each), against 24 negative and 1 safety. High-profile failures such as [intranasal oxytocin in ASD](https://escholarship.org/uc/item/3t5731hc) finished as completed trials, so registry status says nothing about their result.

### 6.4 Biology (`repositioner.biology`)

**Gene-disease evidence** comes from `association_by_datasource_direct` and `_indirect`.

| Treatment | Sources | Why |
|---|---|---|
| Seed sources | `gene2phenotype`, `genomics_england`, `orphanet`, `clingen`, `eva`, `uniprot_variants`, `uniprot_literature`, `gene_burden`, `gwas_credible_sets`, plus GenCC and SysNDD | Human genetic evidence |
| Excluded | `clinical_precedence` | Trial-derived |
| Excluded | `europepmc` | Literature co-mention; drug papers can feed it |
| Separate, evaluated alone | `impc`, `expression_atlas` | Mouse and expression evidence |
| Not used | `cancer_biomarkers`, `cancer_gene_census`, `intogen`, `eva_somatic`, `crispr`, `crispr_screen`, `reactome` | Cancer-focused or not human genetic evidence |

The platform's scoring is reproducible. Recomputing the harmonic sum with the documented weights matched its overall ASD score with a median error of about 3e-6, so a clean score without excluded sources can be computed.

**Drug targets have explicit tiers:**

| Tier | Source | Measured effect |
|---|---|---|
| T1 | ChEMBL curated mechanism | 66.8% of resolved NDD trial drugs |
| T2 | DrugCentral targets | Adds 41 of the 118 drugs lacking T1 |
| T3 | ChEMBL potent human activity, pChEMBL ≥6.5 | Adds 36 of 118 (57 of 118 for T2 and T3 combined) |

T2 and T3 add coverage, not certainty: DrugCentral lists serotonin receptors for amoxicillin. They therefore feed lower support tiers. Even so, 61 drugs remain without a target, including trofinetide, the only drug approved for Rett. That is why **not assessable** must be a separate state.

**Networks:** STRING physical links with the experimental and database channels only, plus IntAct, Reactome and SIGNOR. STRING's combined score includes text mining, which can leak literature into the graph. A separate curated network also gave a weaker result, so the choice of network is itself tested at Gate 3.

**Direction of effect** is curated per (gene, disease group), since one gene can differ by disease. Direction evidence covers only a fraction of candidates today, but the set that matters is small: 166 seed genes are direct, signed drug targets. Curating those by hand covers the direct-target candidate space. Sources are Gene2Phenotype, ClinGen dosage sensitivity, UniProt and primary literature. On the drug side, 92.1% of mechanism rows map to a usable sign.

### 6.5 As-of graph materialiser (`repositioner.graph`)

```python
def build_graph(
    as_of: date,
    holdout: Holdout | None,
    profile: Literal["commercial_safe", "academic"],
    axis: Literal["attention", "support"],
    ledger: Ledger,
) -> GraphBundle: ...
```

The result is sparse matrices per relation, plus node indexes and a content hash. It is deterministic: identical inputs give an identical hash.

| Layer | How it is censored | Status |
|---|---|---|
| Trials | `first_posted ≤ T`; a trial becomes knowable when posted, not when it starts | Field confirmed |
| Trial status and outcome | Used only if the event date is ≤T. If the record was updated after T, status is `unknown`, because the registry overwrites history | Conservative default; AACT can validate it |
| Gene-disease | Open Targets `timeseries` entries with `year ≤ T`, from one release. Each row holds a cumulative yearly score | **Confirmed; validation against older releases is planned** |
| Undated evidence | Excluded from as-of folds: 11.7% of `genomics_england`, 7.8% of `orphanet`, 2.8% of `gene2phenotype` pairs | Measured |
| Mechanisms | Nearest Open Targets `mechanismOfAction` release before T (22.11, 23.12, 24.09 confirmed), or a ChEMBL release (all back to 2016 listed) | Older layouts need a spike |
| Network | Latest STRING version released by T (v11.0 from 2019, v11.5, v12.0 and v12.5 are confirmed). Earlier cutoffs have no usable release, so they use v11.0 and report it as an L5 warning | Confirmed |
| Ontologies | Current release; structural, so low risk | Accepted |
| Resolver dictionary | Current release | Accepted and disclosed |

The yearly history removes most of the anticipated work of harmonising old release schemas. Open Targets changed layout twice in this period, from camelCase under `etl/parquet` to snake_case in 25.03, then restructured clinical tables by 26.09.

**Holdouts close over relationships.** Holding out ASD removes every trial-derived edge to the whole ASD group, including descendants and sibling IDs. Bumetanide, for example, sits under three separate ASD IDs. Holding out a drug removes its whole `pharm_entity`.

**Axis enforcement:** `axis="support"` raises an error if any `trial_derived` or `label` edge reaches the bundle.

### 6.6 Scorers (`repositioner.models`)

All scorers share one interface and output format, so the harness can compare any of them.

```python
class Scorer(Protocol):
    name: str
    axis: Literal["attention", "support"]
    def fit(self, graph: GraphBundle, config: ScorerConfig) -> None: ...
    def score(self, diseases: list[str], drugs: list[str]) -> ScoreTable: ...
    # ScoreTable: disease_id, drug_id, score, assessable, explanation_ref
```

**Attention models:**

| ID | Model | Purpose |
|---|---|---|
| A0 | Popularity | Floor |
| A1 | Item-based CF over the drug-disease matrix | Current best; simple and explainable |
| A2 | Temporal indication flow: learned routes such as depression or schizophrenia to ASD | The "cross-talk" contribution, time-respecting by construction |
| A3 | Knowledge-graph embedding on the trial graph (PyKEEN) | Tests whether more model helps |
| A4, A4E | Similarity between a drug's trial text and a disease's trial text, by TF-IDF with an IDF per fold, or by sentence embeddings | Tests whether what trials say adds to which pairs they link |
| A4S | A4 reading only records with no update after the cutoff | Shows how much post-cutoff editing of registry text could matter |
| A5, A5E | Mean within-disease rank of A1 and A4 or A4E | The combination that the text ablation judges |

**Support models:**

| ID | Model | Purpose |
|---|---|---|
| S0 | Direct genetic support | Floor (RR 3-4 in the probe) |
| S1 | S0 with the direction gate | Removes wrong-direction candidates |
| S2 | Network proximity z-score ([Guney 2016](https://doi.org/10.1038/ncomms10331)) with a degree-matched null | Standard network-medicine baseline |
| S3 | Random walk or heat diffusion with hub correction | The method named in the brief |
| S4 | TransE on the trial-free graph, scored by a path query (drug to gene to disease), because that graph has no drug-disease relation | Tests non-linear structure |
| S5 | R-GCN with neighbour sampling, **only if Gate 3 passes** | Transfer across diseases |
| S6 | LightGBM ranker over S0, S3 and pathway overlap, trained on earlier global tested pairs with NDD groups excluded | Calibration and fusion within the support axis |

**Text stays on probation.** Trial text is kept only if A5 or A5E beats A1 on development windows: the pooled AP difference across folds must have a lower confidence bound above zero (`gr eval --task TXT`). The bulk registry file has no history, so a document carries the snapshot's wording rather than the wording at posting. A4S exists to show what that could change.

**S5 and S6 labels are current.** Features and the choice of training pairs are as-of, and evaluated pairs are never trained on, but whether a pair was ever approved is known only today. FDA and DailyMed reports carry no approval year, so a label cannot be censored at a cutoff. Any S5 or S6 result must say so, and the E2 report does.

**Two NDD-specific cases need explicit handling:**

- **Small seed sets.** Fragile X has 5 curated genes, Phelan-McDermid 1, and Prader-Willi 6. Fragile X, Phelan-McDermid, Prader-Willi and 22q11 have **no** direct drug targets among their seeds. Proximity statistics are unstable at this size, so seeds are borrowed through HPO similarity and MONDO parents, and the results carry a low-confidence flag. Monogenic and polygenic groups are never pooled in a metric.
- **Sparse direct overlap.** ASD has 30 druggable genes of 199. Propagation exists to reach further, but its value is unproven. Among neuro-psychiatric pairs with no direct support, the top decile by propagation gives RR 1.27 (CI 0.85-1.88) on the curated network and RR 1.67 (CI 1.17-2.38) on STRING. Neither run is as-of, and STRING's score includes text mining. **Gate 3 decides whether this tier ships.**

**Network and embedding models may not outrank direct evidence in the output.** A candidate's support tier is set by the kind of evidence it has:

| Tier | Meaning |
|---|---|
| S-A | Direct target on a curated gene, direction concordant |
| S-B | Direct target on a curated gene, direction unknown |
| S-C | Network or pathway support only; hypothesis-generating |
| Caution | Direction discordant |
| Not assessable | No known human target |

### 6.7 Combining the axes

There is no weighted sum. The output is:

- **Attention percentile** within the disease, among drugs visible at the release date.
- **Support tier**, then a within-tier score.

Default sort: support tier, then lowest attention. Users can re-sort. Attention is not a feature of the support model, and the correlation between the axes is reported as a diagnostic.

### 6.8 Translational overlay (`repositioner.overlay`)

The overlay runs after scoring and never feeds a model, so it cannot leak into evaluation. Oncology agents do surface: TOP1, MAP2K1 and DNMT3A all appear among ASD's direct-target genes, and they bring cytotoxic or oncology drugs with them. The overlay exists for this reason.

| Flag | Source |
|---|---|
| Direction: concordant, discordant, unknown | Curated direction + action sign |
| Paediatric exposure | Trials including children, label paediatric section |
| CNS exposure estimate | CNS MPO from RDKit properties; B3DB if its licence clears |
| Delivery modality | Drug type: small molecule, biologic, oligonucleotide, gene therapy |
| Safety | Open Targets `drug_warning`, `target_safety_event`, significant adverse reactions; openFDA boxed warnings |
| Trial serious events | Posted `seriousEvents` counts, summed across all arms including placebo and comparators, so they describe the trials and never attribute an event to the drug |
| Cytotoxic class | ATC L01 and related classes |
| Evidence status | Tested and failed, tested and ongoing, approved elsewhere |

### 6.9 Evidence cards (`repositioner.serve.release`)

Each candidate gets one card. Values here are placeholders.

```json
{
  "release": "2027.1",
  "disease": {"id": "MONDO_xxxxxxx", "name": "...", "symptom_domain": "..."},
  "drug": {"id": "CHEMBLxxxx", "name": "...", "pharm_entity": "XXXXXXXXXXXXXX", "max_stage": "..."},
  "attention": {"percentile": 0.12, "routes": [{"via": "MONDO_xxxxxxx", "weight": 0.31}]},
  "support": {
    "tier": "S-A",
    "paths": [{"gene": "ENSG...", "symbol": "...", "action": "AGONIST", "disease_mechanism": "LoF",
               "direction": "concordant", "sources": ["gene2phenotype"], "evidence_ids": ["PMID:..."]}]
  },
  "trials": {
    "this_disease": [],
    "related": [{"nct": "NCT........", "condition": "...", "stage": "PHASE2", "role": "experimental",
                 "outcome": "unknown", "children": true, "why_stopped": null}]
  },
  "flags": {"paediatric_exposure": true, "cns_estimate": "...", "modality": "small molecule", "warnings": []},
  "provenance": {"ctgov_processed": "YYYY-MM-DD", "sources": ["..."], "licences": ["..."]},
  "disclaimer": "Research hypothesis. Not a treatment recommendation."
}
```

Failed trials appear on the card with their reasons, because a known failure is one of the most useful things a reader can learn.

### 6.10 Serving (`repositioner.serve`)

A release is a versioned, read-only DuckDB file plus cards.

| Endpoint | Answers |
|---|---|
| `GET /v1/diseases/{id}/candidates` | For this NDD, which drugs? Filters: domain, tier, attention, paediatric |
| `GET /v1/drugs/{id}/indications` | For this drug, which NDDs and domains? |
| `GET /v1/pairs/{drug_id}/{disease_id}` | Why this pair? Returns the full card |
| `GET /v1/trials/related` | Which trials bear on this pair, including failures? |
| `GET /v1/meta` | Release version, data dates, attributions |

The UI is a thin Streamlit app with a two-axis plot, filters and card view. **A graph database is not part of the core path.** Nothing here needs online traversal, and all pre-computed paths are in the cards. A Neo4j export can be added for exploration if someone needs it.

---

## 7. Evaluation

The harness is built before any new model, because model choices cannot be judged and leaks cannot be found without it.

### Tasks

| ID | Question | Label | Primary metrics |
|---|---|---|---|
| E0 | Is entity resolution right? | Annotated gold sample | Precision, recall, coverage, annotator agreement |
| E1 | Does attention predict new trials? | First trial after T, for drugs tested elsewhere before T | AP, hits@100, enrichment at 1%, pooled and per group |
| E2 | Does support predict success? | Regulator-sourced approval vs no approval, among tested pairs, calendar-matched cohorts | Risk ratio, within-disease AUROC |
| E3 | Does support extend beyond direct evidence? | E2, restricted to pairs with no direct support | Top-decile risk ratio |
| E4 | Are known NDD outcomes ranked sensibly? | Adjudicated NDD truth table | Rank distribution, permutation p-values; descriptive |
| E5 | Are known failures distinguished from successes? | Adjudicated failures vs successes | Paired rank comparison; descriptive |
| E6 | Do clinicians find the output plausible? | Blinded review with decoys | Plausibility rating vs decoys |

### Floors to beat

| Task | Floor | Measured value |
|---|---|---|
| E1 | Popularity | Macro AUROC 0.78, AP 0.018 at T=2018; base rate 0.2% |
| E1 | CF | Macro AUROC 0.90, AP 0.058 at T=2018 |
| E2 | Direct genetic support | RR 3.1-4.3 across calendar-matched cohorts |
| E3 | Propagation on a literature-free, as-of network | Curated network, not as-of: RR 1.27, CI crosses 1 |

**AUROC is secondary and is always printed next to its floor.** With the base rate near 0.2%, a model with no disease knowledge already scores about 0.8. Any AUROC claim, such as the 0.894 seen in a search result for an ASD repository, is uninterpretable without this comparison.

### Truth tables

Neither `clinical_indication` nor `maxClinicalStage` is usable as ground truth without review. Measured errors in Open Targets `APPROVAL` records:

| Case | Record | Reality |
|---|---|---|
| Oxytocin, ASD | APPROVAL (TTD, ClinicalTrials.gov) | [Negative phase 2 trial](https://escholarship.org/uc/item/3t5731hc) (P=0.61); not approved for ASD |
| Altropane, ADHD | APPROVAL (TTD) | Imaging agent |
| Dasotraline, ADHD | APPROVAL (TTD, ClinicalTrials.gov) | Investigational drug |
| Caffeine and modafinil, ADHD | APPROVAL (ATC-derived) | ATC class membership, not an ADHD approval |
| Fenfluramine, Lennox-Gastaut | PHASE_3 | [FDA approved, March 2022](https://www.ucb.com/newsroom/press-releases/article/us-fda-approves-finteplar-vfenfluramine-oral-solution-for-treatment-of-seizures-associated-with-lennox-gastaut-syndrome-lgs) |
| Diazoxide choline, Prader-Willi | PHASE_3 | [FDA approved, March 2025](https://www.drugs.com/newdrugs/fda-approves-vykat-xr-diazoxide-choline-hyperphagia-prader-willi-syndrome-6483.html) |
| Ganaxolone, CDKL5 | No record under this disease ID family | [FDA approved, March 2022](https://www.fda.gov/drugs/news-events-human-drugs/fda-approves-drug-treatment-seizures-associated-rare-disease-patients-two-years-age-and-older) |

Truth therefore lives in `curation/ndd_truth.csv`: disease, symptom domain, drug, tier, citation, date first known, adjudicator. Tiers are:

- **T1:** regulator-approved for that disease or domain.
- **T2:** positive adequate randomised trial or guideline.
- **T3:** mixed evidence.
- **N1:** failed adequate trial.

Dates matter. The [March 2026 leucovorin label](https://www.factcheck.org/2026/03/no-broad-autism-approval-for-leucovorin-despite-fda-commissioners-prior-suggestions/) covers FOLR1-variant cerebral folate deficiency, not autism, so it must not be recorded as an ASD approval.

For global benchmarks, approval requires a regulator or label source (FDA, EMA, PMDA, DailyMed), and ATC-class or registry-only records do not count.

### Folds

Windows do not overlap, and tuning never touches the sealed one.

| Purpose | Task | Train through | Test window | Pairs with a mechanism target |
|---|---|---|---|---|
| Development | E1 | 2014 | 2015-2016 | 29 |
| Development | E1 | 2016 | 2017-2018 | 29 |
| Development | E1 | 2018 | 2019-2020 | 23 |
| **Sealed** | E1 | 2020 | 2021 onward | 61 |
| Development | E2, E3 | n/a | First trial 2005-2012 | Size at build |
| **Sealed** | E2, E3 | n/a | First trial 2013-2018 | Size at build |

The sealed cohorts are not fully virgin. The probe already computed floor and propagation numbers on data after 2020 for planning, and the pre-registration must say so. New models have not been tuned on them.

**Statistical power is limited, and reporting has to reflect that.** At AUROC near 0.9, 61 pooled positives give roughly ±0.05, while ASD alone (26 positives) gives about ±0.08 and a group with 6 positives about ±0.16 (Hanley-McNeil estimates). Therefore:

- Pooled NDD and neuro-psychiatric results are confirmatory.
- Per-group results are descriptive.
- Comparisons use paired bootstrap resampling.
- Multiple hypotheses are corrected with Benjamini-Hochberg.

### Leak tests

These run automatically on every graph build and every evaluation.

| ID | Leak | Measured example | Assertion |
|---|---|---|---|
| L1 | Held-out pair's trial edge remains | 55% of approved pairs have a same-disease trial edge | No trial-derived path between held-out entities |
| L2 | Sibling disease IDs remain | Bumetanide under three ASD IDs | Closure over group and descendants |
| L3 | Trial evidence recycled as biology | Risperidone rank 1 → 122 | Support bundle has no `trial_derived` edges; `clinical_precedence` absent |
| L4 | Literature channels | STRING text mining, Europe PMC | Disallowed channels absent from default build |
| L5 | Future biology | ASD genes 25 → 199 | All `valid_from ≤ T`; undated evidence excluded |
| L6 | Labels from the trial corpus | Oxytocin marked approved | Truth comes only from adjudicated or regulator sources |
| L7 | Same drug under another identity | Methylphenidate, dexmethylphenidate | Holdout at `pharm_entity` level |
| L8 | Later outcomes in features | Status overwritten by registry | Outcome fields censored by event date |
| L9 | Future candidates | Drug first seen after T | Candidate universe limited to entities visible at T |
| L10 | Tuning on sealed windows | n/a | Sealed data loads only with `--unseal`, which is logged |

The harness also tests itself:

- A deliberately planted leak must be detected.
- Shuffled labels must give AUROC near 0.5.
- The Open Targets overall score including clinical evidence runs as a **positive control for leakage**, so it should look strong on leaky metrics and be flagged.

### Clinician review

The brief's "manually inspect novel suggestions" invites confirmation bias, so review is blinded. Two or three clinicians rate top candidates mixed with decoys drawn from matched low-support drugs. They use a fixed rubric covering mechanism, paediatric feasibility and prior evidence. Analysis compares ratings against decoys, and agreement is reported.

---

## 8. Engineering

### Repository layout

```text
graph-repositioner/
  pyproject.toml, uv.lock, dvc.yaml
  configs/
    sources.yaml            pinned versions, URLs, licences, profile membership
    scope_ndd.yaml          NDD groups, tiers, disease IDs
    graph.yaml              seed sources, exclusions, network channels
    models/, eval/          scorer settings, folds, floors
  curation/                 versioned human decisions
    drug_mappings.sssom.tsv
    condition_mappings.sssom.tsv
    gene_direction.csv
    ndd_truth.csv
    annotation/             gold samples and annotator files
  src/repositioner/
    ingest/  resolve/  trials/  biology/  graph/
    models/  evaluate/  overlay/  serve/
    config.py  schemas.py  cli.py
  tests/
    fixtures/               synthetic world in the real source shapes, plus real registry records
  docs/
  data/                     git-ignored, hashes tracked by DVC, under GR_DATA_ROOT
```

CLI: `gr snapshot`, `gr register`, `gr ingest`, `gr resolve`, `gr evidence build`, `gr evidence text`, `gr evidence embed`, `gr curation worksheet`, `gr validate`, `gr graph build --as-of 2018-12-31 --holdout ASD --axis support`, `gr score`, `gr eval`, `gr gate`, `gr review`, `gr labels`, `gr release build`, `gr serve`, `gr ui`.

### Stack

Versions are those PyPI served on 2026-11-04. Compatibility between them has not been tested; `uv.lock` settles this in WP0.1.

| Need | Choice | Why, and what was rejected |
|---|---|---|
| Runtime | Python 3.12, uv, WSL2 Ubuntu | Python 3.14 is default in WSL but riskier for ML wheels; 3.12 is available on Windows through `py`, and `uv` is installed in WSL only |
| Analytics | DuckDB 2.0, Polars 2.1, Parquet | Handles larger-than-memory data on one machine; no server. Note that DuckDB 2.0 rejects the old `x -> x` lambda syntax |
| Schemas | Pandera 0.35, Pydantic 2.14 | Data contracts at each layer |
| Pipeline | DVC 3.67, Typer 0.27 | Versions both data and stages, and works across platforms |
| Graph maths | SciPy 1.18 sparse, NetworkX 3.7 for small analyses | Sparse propagation ran hundreds of diseases on CPU in the probe without trouble |
| Embeddings | PyKEEN 1.11, PyTorch 2.15 | Standard KGE library |
| GNN (gated) | PyTorch Geometric 2.8 | Only if Gate 3 passes |
| Ranking | LightGBM 4.7 | Interpretable, fast |
| Chemistry | RDKit 2026.9 | InChIKey, fingerprints, CNS properties |
| Mappings | sssom 0.4, oaklib 0.7 | Standard mapping format and ontology access |
| Text | sentence-transformers 6.2; Claude for adjudication | Deterministic methods come first |
| Tracking | MLflow 3.18 (local) | Metrics per run |
| Serving | FastAPI 0.162, Streamlit 1.66 | Thin layer over a read-only store |

### Machine limits

Measured on this workstation: 24 GB RAM, RTX 4050 with 6 GB VRAM (visible inside WSL2), 16 threads, **72 GB free on C:**.

WSL reports a 1 TB disk, but its virtual disk lives on C:, so 72 GB is the real limit.

| Item | Size | Policy |
|---|---|---|
| Registry JSON, 610,050 studies averaging 17.3 KB | About 10.6 GB unpacked | Keep zip and Parquet; never unpack to disk |
| Open Targets tables used | Direct associations 0.8 GB, indirect about 2.6 GB, interactions 0.24 GB, others small | Keep the pinned release |
| ChEMBL SQLite | 5.4 GB compressed, larger unpacked | Extract needed tables to Parquet, then delete; keep hash and version |
| STRING physical detailed | Tens of MB | Keep required versions |

Target footprint is under 40 GB. Propagation and CF run on CPU, and embeddings should fit in 6 GB VRAM. A GNN on the full graph probably needs a rented GPU, which only matters if Gate 3 passes.

### Test layers

| Layer | Examples |
|---|---|
| Unit | Arm role logic, name cleaning, harmonic recomputation against published scores |
| Contract | Pandera schema per table; ID patterns; no orphan edges |
| Regression | "autistic disorder" never maps to tic disorder; methylphenidate and dexmethylphenidate share a `pharm_entity`; "ZX008" resolves to fenfluramine |
| Leakage | L1-L10 on the fixture graph, including planted leaks |
| End-to-end | Fixture pipeline from snapshot to release, in CI, in minutes |
| Analytic | Propagation matches a hand-solved small graph; determinism by content hash |

---

## 9. Positioning and compliance

- **Research use only.** No patient-level input, and every view and card says the output is a hypothesis. Take regulatory advice before any clinical deployment.
- **Registry terms.** The ClinicalTrials.gov [terms](https://clinicaltrials.gov/about-site/terms-conditions) require attribution, display of the processing date, and a description of modifications, and they prohibit asserting proprietary rights in the data. Cards carry the date, and `docs/` will describe the modifications.
- **Share-alike.** ChEMBL and DrugCentral are share-alike. Have counsel confirm how this affects any redistributed database or commercial release before distribution.
- **Patent interaction.** Patent claims must cover the processing method and not the data. See the [plan's patent track](IMPLEMENTATION_PLAN.md#patent-track). This repository was not publicly visible on 2026-11-04 (anonymous GitHub API returned 404). Keep it private until the patent decision, because these documents describe the potentially claimable method.
- **No private data.** Every source is public or aggregate.

---

## 10. Decision log

| # | Decision | Rejected | Reason |
|---|---|---|---|
| 1 | Two axes, no blended score | Single link-prediction score | Entry and success have different predictors; blending lowered AP |
| 2 | JSON v2 bulk file as primary | XML dump | XML now sits on a legacy path; JSON is the native format |
| 3 | Registry as truth for arms and dates, Open Targets for mapping at scale | Parse-only, or Open Targets only | Open Targets covers 95.9% of trials but has no arm roles, and 16% of its name-matched drug entries are comparator-only |
| 4 | Yearly history for as-of gene-disease data | Rebuild from old releases | One release is enough, avoiding repeated schema migration |
| 5 | Exclude `clinical_precedence` and `europepmc` from seeds | Use overall score | Direct leak, measured |
| 6 | MONDO, registry MeSH and curation for conditions | UMLS as core | UMLS needs a per-person licence and isn't necessary |
| 7 | GenCC, SysNDD, Open Targets for genes | DisGeNET, OMIM, SFARI as core | Licence fit, given the patent and commercial interest |
| 8 | Direction as a gate with hand curation | Direction as a soft feature | Wrong-direction candidates dominate where direction is known |
| 9 | Hand review for NDD strings, sampling elsewhere | Fully automated resolver | 1,303 unique strings is affordable, and errors there cost the most |
| 10 | Simple models first, GNN behind a gate | GNN as main model | Propagation shows no clear gain so far; NDD labels are scarce |
| 11 | DuckDB and Parquet, cards pre-computed | Neo4j in core path | No online traversal needed |
| 12 | Keep all phases as attributes | Filter to Phase I-III | Would drop 28% of NDD drug trials |
| 13 | Commercial-safe default profile, academic as sensitivity run | Academic-only sources by default | Keeps the commercial path open; confirm with counsel |
