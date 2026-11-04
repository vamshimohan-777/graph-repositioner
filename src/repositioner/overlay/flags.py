"""Paediatric, CNS, safety and class flags for a drug.

These exist because a network score alone can recommend the wrong kind of drug. TOP1, MAP2K1 and DNMT3A are among
ASD's direct-target genes in the data, and they bring cytotoxic and oncology drugs with them.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from repositioner.config import Settings
from repositioner.dbutil import connect, read_parquet, sql_list
from repositioner.resolve.scope import Scope

SMALL_MOLECULE = "small molecule"
ONCOLOGY_AREA = "cancer or benign tumor"
SERIOUS_WARNINGS = {"Black Box Warning", "Withdrawn"}
SERIOUS_EVENT_NOTE = (
    "Posted counts summed across all arms of trials testing this drug, including placebo and comparators. "
    "They show what was seen in those trials, and do not attribute any event to this drug."
)


def cns_estimate(smiles: str | None) -> dict | None:
    """A partial CNS MPO from four properties RDKit can compute. It has no pKa or logD, so it is only an estimate."""
    if not smiles:
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
    except ImportError:
        return None
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None

    def ramp(value: float, full: float, zero: float) -> float:
        if value <= full:
            return 1.0
        return max(0.0, 1.0 - (value - full) / (zero - full))

    logp = Crippen.MolLogP(molecule)
    weight = Descriptors.MolWt(molecule)
    tpsa = rdMolDescriptors.CalcTPSA(molecule)
    donors = Lipinski.NumHDonors(molecule)
    tpsa_score = ramp(tpsa, 90.0, 120.0) if tpsa >= 40.0 else max(0.0, (tpsa - 20.0) / 20.0)
    score = (ramp(logp, 3.0, 5.0) + ramp(weight, 360.0, 500.0) + tpsa_score + ramp(donors, 0.5, 3.5)) / 4.0
    label = "high" if score >= 0.75 else ("moderate" if score >= 0.5 else "low")
    return {"score": round(score, 3), "label": label, "basis": "partial CNS MPO: no pKa or logD"}


class Overlay:
    """Loads everything once, then answers per drug."""

    def __init__(self, settings: Settings, scope: Scope, ot_version: str | None = None) -> None:
        self.settings = settings
        self.scope = scope
        self._flags: dict[str, dict] = {}
        ot = ot_version or settings.current_version("opentargets")
        staged = settings.paths.staged("opentargets", ot)
        con = connect()
        self.entities: dict[str, dict] = {}
        self.entity_of: dict[str, str] = {}
        entities = settings.paths.biology / "drug_entities.parquet"
        for entity, name, parents, drugs, kind, smiles, stage in con.execute(
            f"SELECT pharm_entity, name, parent_ids, drug_ids, drug_type, smiles, max_stage FROM {read_parquet(entities)}"
        ).fetchall():
            self.entities[entity] = {"name": name, "drug_type": kind, "smiles": smiles, "max_stage": stage}
            for chembl_id in [*(parents or []), *(drugs or [])]:
                self.entity_of[chembl_id] = entity

        self.warnings: dict[str, list[dict]] = defaultdict(list)
        self._load_optional(
            con, staged / "drug_warnings.parquet", self._add_warning, "chembl_id, warning_type, toxicity_class, year"
        )
        self.adverse: dict[str, list[tuple[float, str]]] = defaultdict(list)
        self._load_optional(con, staged / "adverse_reactions.parquet", self._add_adverse, "chembl_id, event, llr")
        self.labels: dict[str, dict] = {}
        labels = settings.paths.staged("openfda", "live") / "labels.parquet"
        self._load_optional(con, labels, self._add_label, "drug_name, found, has_pediatric_section, has_boxed_warning")
        self.atc: dict[str, set[str]] = defaultdict(set)
        chembl = settings.paths.staged("chembl", settings.current_version("chembl")) / "atc_classes.parquet"
        self._load_optional(con, chembl, self._add_atc, "parent_chembl_id, level2")

        self.paediatric: dict[str, int] = {}
        evidence = settings.paths.trials / "trial_evidence.parquet"
        if evidence.exists():
            self.paediatric = dict(
                con.execute(
                    f"""SELECT pharm_entity, count(DISTINCT nct_id) FROM {read_parquet(evidence)}
                        WHERE includes_children GROUP BY 1"""
                ).fetchall()
            )
        self.serious_events: dict[str, list[dict]] = defaultdict(list)
        events = settings.paths.staged("ctgov", settings.current_version("ctgov")) / "serious_events.parquet"
        if evidence.exists() and events.exists():
            roles = sql_list(settings.graph.trials.hypothesis_roles)
            for entity, term, organ, affected, at_risk, trials in con.execute(
                f"""
                WITH tested AS (
                    SELECT DISTINCT pharm_entity, nct_id FROM {read_parquet(evidence)} WHERE role IN {roles}
                ),
                counted AS (
                    SELECT t.pharm_entity, e.term, any_value(e.organ_system) AS organ, sum(e.num_affected) AS affected,
                           sum(e.num_at_risk) AS at_risk, count(DISTINCT e.nct_id) AS trials
                    FROM tested t JOIN {read_parquet(events)} e USING (nct_id)
                    WHERE e.num_affected > 0 GROUP BY 1, 2
                ),
                ranked AS (
                    SELECT *, row_number() OVER (PARTITION BY pharm_entity ORDER BY affected DESC, term) AS position
                    FROM counted
                )
                SELECT pharm_entity, term, organ, affected, at_risk, trials FROM ranked WHERE position <= 5
                ORDER BY pharm_entity, position
                """
            ).fetchall():
                self.serious_events[entity].append(
                    {
                        "term": term,
                        "organ_system": organ,
                        "affected": int(affected),
                        "at_risk": int(at_risk),
                        "trials": int(trials),
                    }
                )
        self.approved: dict[str, set[str]] = defaultdict(set)
        labels_path = settings.paths.labels / "global_labels.parquet"
        if labels_path.exists():
            for entity, disease in con.execute(
                f"SELECT pharm_entity, disease_id FROM {read_parquet(labels_path)} WHERE approved"
            ).fetchall():
                self.approved[entity].add(disease)

    @staticmethod
    def _load_optional(con, path: Path, add, columns: str) -> None:
        if path.exists():
            for row in con.execute(f"SELECT {columns} FROM {read_parquet(path)}").fetchall():
                add(*row)

    def _add_warning(self, chembl_id, kind, toxicity, year) -> None:
        entity = self.entity_of.get(chembl_id)
        if entity:
            self.warnings[entity].append({"type": kind, "toxicity": toxicity, "year": year})

    def _add_adverse(self, chembl_id, event, llr) -> None:
        entity = self.entity_of.get(chembl_id)
        if entity:
            self.adverse[entity].append((llr or 0.0, event))

    def _add_label(self, name, found, pediatric, boxed) -> None:
        if name:
            self.labels[name.lower()] = {"found": found, "paediatric_section": pediatric, "boxed_warning": boxed}

    def _add_atc(self, chembl_id, level2) -> None:
        entity = self.entity_of.get(chembl_id)
        if entity and level2:
            self.atc[entity].add(level2)

    def oncology_dominant(self, entity: str) -> bool:
        """True if at least half of a drug's approved diseases are cancers."""
        diseases = self.approved.get(entity, set())
        if not diseases:
            return False
        cancers = sum(1 for d in diseases if ONCOLOGY_AREA in self.scope.therapeutic_area_names(d))
        return cancers / len(diseases) >= 0.5

    def flags(self, entity: str) -> dict:
        if entity not in self._flags:
            self._flags[entity] = self._compute_flags(entity)
        return self._flags[entity]

    def _compute_flags(self, entity: str) -> dict:
        info = self.entities.get(entity, {})
        kind = info.get("drug_type")
        warnings = self.warnings.get(entity, [])
        unique_warnings = sorted({(w["type"] or "", w["toxicity"] or "") for w in warnings})
        label = self.labels.get((info.get("name") or "").lower(), {})
        adverse = [event for _, event in sorted(self.adverse.get(entity, []), reverse=True)[:5]]
        return {
            "modality": kind,
            "needs_cns_delivery": bool(kind) and kind.lower() != SMALL_MOLECULE,
            "cns_estimate": cns_estimate(info.get("smiles")),
            "paediatric_trials": self.paediatric.get(entity, 0),
            "label_paediatric_section": label.get("paediatric_section"),
            "boxed_warning": label.get("boxed_warning"),
            "serious_warning": any(w["type"] in SERIOUS_WARNINGS for w in warnings),
            "warnings": [{"type": t, "toxicity": x} for t, x in unique_warnings][:10],
            "top_adverse_events": adverse,
            "trial_serious_events": {
                "events": self.serious_events.get(entity, []),
                "note": SERIOUS_EVENT_NOTE,
            },
            "cytotoxic_class": any(code.startswith("L01") for code in self.atc.get(entity, ())),
            "oncology_dominant": self.oncology_dominant(entity),
        }

    def approved_elsewhere(self, entity: str, group_members: frozenset[str]) -> bool:
        return bool(self.approved.get(entity, set()) - set(group_members))
