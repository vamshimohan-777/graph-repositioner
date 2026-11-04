# Gold annotations

`gr eval --task E0` reads every `*.csv` here and reports precision, recall, coverage and annotator agreement.

| Column | Meaning |
|---|---|
| `kind` | `drug` or `condition` |
| `sample` | `ndd` or `global`. Gate 1 thresholds differ by sample |
| `mention` | The raw string, as it appears in the registry |
| `annotator_a`, `annotator_b` | Each annotator's ID: ChEMBL ID for drugs, disease ID for conditions, or `none` |
| `gold` | The adjudicated ID, or `none` if the mention has no valid mapping |

Use `gr resolve sample --kind drug --ndd 500 --global 300` to draw the blank sample files, and the same command with `--kind condition` or `--kind role` for the others.

For `role` rows, `mention` holds `NCT ID:intervention index` and `intervention` holds its name. Record `experimental`, `comparator`, `other` or `unknown`, as read from the trial's arm descriptions.
