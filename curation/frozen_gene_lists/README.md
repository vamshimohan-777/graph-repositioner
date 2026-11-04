# Frozen gene lists

Published gene lists, kept exactly as each paper reports them. They exist for sensitivity runs and never act as seeds
in a primary run. `configs/gene_sets.yaml` gives each one's citation and publication date, and a backtest fold can only
use a list published by its cutoff.

| File | Paper | Taken from | Genes |
|---|---|---|---|
| `fu_2022_fdr001.csv` | Fu et al., Nat Genet 2022 | Supplementary Table 11, column `ASD72` (TADA-ASD FDR at most 0.001) | 72 |
| `fu_2022_fdr05.csv` | Fu et al., Nat Genet 2022 | Supplementary Table 11, column `ASD185` (TADA-ASD FDR at most 0.05) | 185 |
| `satterstrom_2020.csv` | Satterstrom et al., Cell 2020 | Fu et al. Supplementary Table 11, column `Satterstrom102` (FDR at most 0.1) | 102 |
| `demontis_2023.csv` | Demontis et al., Nat Genet 2023 | Supplementary Table 7, genes mapped by credible sets at 27 loci | 76 |

The extraction checked each count against the number the paper states. `gene_id` is the Ensembl ID from the same table,
which survives gene renames. Satterstrom's list comes through Fu's table rather than Cell's own supplement, because
Fu's table uses current gene symbols for the same genes. Anyone needing the original wording should check Cell's table.

These are short lists of gene names copied from published tables. Check the publishers' reuse terms before this
repository goes public.
