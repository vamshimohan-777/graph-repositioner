# Curation files

Human decisions live here, in git, so they are reviewable and survive every rebuild.
A curated value always beats anything computed.

| File | Holds | Read by |
|---|---|---|
| `drug_mappings.sssom.tsv` | Manual drug mention mappings and non-drug decisions | `gr resolve drugs` |
| `condition_mappings.sssom.tsv` | Manual condition mention mappings | `gr resolve conditions` |
| `condition_roles.csv` | Per-trial condition role and symptom domain overrides | `gr resolve conditions` |
| `gene_direction.csv` | Disease mechanism per gene and scope (group, or `NDD_generic`) | `gr evidence build` |
| `ndd_truth.csv` | NDD outcomes for evaluation only. Never a model feature | `gr evidence build`, `gr eval` |
| `annotation/` | Gold samples and annotator files for entity resolution | `gr eval --task E0` |
| `frozen_gene_lists/` | Published gene lists, frozen at publication, for sensitivity runs only | `gr evidence build`, `gr eval --task robustness` |

`gr curation worksheet` writes `gene_direction_todo.csv` and `truth_todo.csv` under the data root's `review/` folder,
listing what to adjudicate next with the evidence already gathered. It never changes a file here.

## Status of the seed rows

`ndd_truth.csv` and `gene_direction.csv` ship with a few seed rows marked `seed_needs_adjudication`.
They are starting points, not adjudicated truth. A clinician or geneticist must confirm the mechanism,
the citation and the date, then set `status` to `adjudicated` and fill in `adjudicator`.

Evaluation uses adjudicated rows only unless you pass `--include-seed-truth`, and any report produced
that way says so.

## Truth tiers

| Tier | Meaning |
|---|---|
| T1 | Regulator-approved for that disease or symptom domain |
| T2 | Positive adequate randomised trial or guideline |
| T3 | Mixed evidence |
| N1 | Failed adequate trial |

Dates matter, because a fold must not know an outcome before `date_first_known`. Record the domain too:
risperidone's ASD approval covers irritability, and the March 2026 leucovorin label covers FOLR1-variant
cerebral folate deficiency, so it is not an ASD approval.
