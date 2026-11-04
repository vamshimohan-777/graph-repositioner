"""A small synthetic world, written in the same shapes as the real sources.

It is built so that outcomes are known in advance:

- Psychiatric drugs tried for depression or schizophrenia later reach ASD, so trial-network similarity should beat
  popularity. Oncology drugs are tried very widely but never reach ASD, which makes popularity a poor guide.
- Drugs on curated seed genes get approved far more often across the non-NDD diseases, so genetic support should
  enrich for approval.
- DRD2 is an ASD "gene" only through clinical precedence, the leak the system must remove.
- GRIN2B causes disease by loss of function, so an inhibitor is discordant and an activator is concordant.
- Some ASD genes are published only after 2018, so a 2018 graph must not see them.
"""

from __future__ import annotations

import gzip
import json
import random
import shutil
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from repositioner.config import Settings, repo_root

OT = "26.09"
PSYCH = "MONDO_0002025"
NEURO = "EFO_0000618"
ONCO = "MONDO_0045024"


def key(i: int) -> str:
    """A unique fake InChIKey, so each drug is its own pharm_entity."""
    text = f"{i:014d}".translate(str.maketrans("0123456789", "ABCDEFGHIJ"))
    return f"{text}-UHFFFAOYSA-N"


@dataclass
class World:
    drugs: list[dict] = field(default_factory=list)
    diseases: list[dict] = field(default_factory=list)
    genes: list[dict] = field(default_factory=list)
    trials: list[dict] = field(default_factory=list)
    reports: list[dict] = field(default_factory=list)
    mechanisms: list[dict] = field(default_factory=list)
    associations: dict[tuple[str, str, str], dict] = field(default_factory=dict)
    indications: list[dict] = field(default_factory=list)
    nct: int = 100000

    def add_drug(
        self,
        drug_id,
        name,
        inchi=None,
        parent=None,
        kind="Small molecule",
        synonyms=(),
        trades=(),
        stage="PHASE_2",
        smiles="CCO",
    ):
        self.drugs.append(
            {
                "id": drug_id,
                "name": name,
                "inchiKey": inchi if inchi is not None else key(len(self.drugs)),
                "parentId": parent,
                "drugType": kind,
                "canonicalSmiles": smiles,
                "maximumClinicalStage": stage,
                "synonyms": [{"label": s, "source": "test"} for s in synonyms],
                "tradeNames": [{"label": s, "source": "test"} for s in trades],
            }
        )

    def add_disease(self, disease_id, name, areas=(), parents=(), descendants=(), mesh=(), omim=(), exact=()):
        self.diseases.append(
            {
                "id": disease_id,
                "name": name,
                "parents": list(parents),
                "ancestors": list(parents),
                "descendants": list(descendants),
                "therapeuticAreas": list(areas),
                "exactSynonyms": list(exact),
                "relatedSynonyms": [],
                "narrowSynonyms": [],
                "broadSynonyms": [],
                "dbXRefs": [f"MESH:{m}" for m in mesh] + [f"OMIM:{o}" for o in omim],
            }
        )

    def add_gene(self, gene_id, symbol, pathways=()):
        number = gene_id[-6:]
        self.genes.append(
            {
                "id": gene_id,
                "approvedSymbol": symbol,
                "biotype": "protein_coding",
                "proteinIds": [
                    {"id": f"ENSP{number}", "source": "ensembl_PRO"},
                    {"id": f"P{number}", "source": "uniprot_swissprot"},
                ],
                "pathways": [{"pathwayId": p, "pathway": f"Pathway {p}", "topLevelTerm": "Test"} for p in pathways],
            }
        )

    def add_association(self, gene, disease, source, score, year):
        """A cumulative score that becomes non-zero in the given year. A None year means undated evidence."""
        years = (
            []
            if year is None
            else [
                {
                    "year": y,
                    "associationScore": score if y >= year else 0.0,
                    "novelty": 0.0,
                    "yearlyEvidenceCount": None,
                }
                for y in range(2005, 2027)
            ]
        )
        years.append({"year": None, "associationScore": score, "novelty": 0.0, "yearlyEvidenceCount": None})
        self.associations[(gene, disease, source)] = {
            "diseaseId": disease,
            "targetId": gene,
            "aggregationType": "datasourceId",
            "aggregationValue": source,
            "associationScore": score,
            "evidenceCount": 1,
            "timeseries": years,
            "currentNovelty": 0.0,
        }

    def add_trial(
        self,
        posted,
        conditions,
        drugs,
        comparator=(),
        phases=("PHASE2",),
        status="COMPLETED",
        purpose="TREATMENT",
        why=None,
        children=False,
        title=None,
        stop=(),
        report=True,
        condition_ids=None,
        drug_ids=None,
        p_values=(),
        results_posted=None,
        updated=None,
        kind="DRUG",
    ):
        self.nct += 1
        nct = f"NCT00{self.nct}"
        arms = [{"label": "treatment", "type": "EXPERIMENTAL"}]
        interventions = [
            {"type": kind, "name": name, "otherNames": [], "armGroupLabels": ["treatment"]} for name in drugs
        ]
        if comparator:
            arms.append({"label": "control", "type": "ACTIVE_COMPARATOR"})
            interventions += [
                {"type": "DRUG", "name": name, "otherNames": [], "armGroupLabels": ["control"]} for name in comparator
            ]
        study = {
            "protocolSection": {
                "identificationModule": {
                    "nctId": nct,
                    "briefTitle": title or f"Study of {drugs[0]}",
                    "officialTitle": None,
                },
                "statusModule": {
                    "overallStatus": status,
                    "whyStopped": why,
                    "startDateStruct": {"date": str(posted)},
                    "studyFirstPostDateStruct": {"date": str(posted)},
                    "lastUpdatePostDateStruct": {"date": str(updated or posted)},
                },
                "designModule": {
                    "studyType": "INTERVENTIONAL",
                    "phases": list(phases),
                    "designInfo": {"primaryPurpose": purpose},
                    "enrollmentInfo": {"count": 50},
                },
                "conditionsModule": {"conditions": list(conditions), "keywords": []},
                "armsInterventionsModule": {"armGroups": arms, "interventions": interventions},
                "eligibilityModule": {
                    "stdAges": ["CHILD", "ADULT"] if children else ["ADULT"],
                    "minimumAge": "18 Years",
                },
                "descriptionModule": {
                    "briefSummary": f"A test trial of {' and '.join(drugs)} in {' and '.join(conditions)}."
                },
                "outcomesModule": {"primaryOutcomes": [{"measure": "Change in score"}]},
            },
            "derivedSection": {},
            "hasResults": bool(p_values),
        }
        if p_values:
            study["protocolSection"]["statusModule"]["resultsFirstPostDateStruct"] = {
                "date": str(results_posted or posted)
            }
            study["resultsSection"] = {
                "outcomeMeasuresModule": {
                    "outcomeMeasures": [
                        {
                            "type": "PRIMARY",
                            "title": "Primary",
                            "analyses": [{"pValue": p, "statisticalMethod": "ANCOVA"} for p in p_values],
                        }
                    ]
                }
            }
        self.trials.append(study)
        if report:
            self.reports.append(
                {
                    "id": nct.lower(),
                    "origin": "CLINICAL_TRIAL",
                    "source": "ClinicalTrials.gov",
                    "type": "INDICATION",
                    "clinicalStage": "PHASE_2",
                    "trialPhase": "PHASE2",
                    "trialOverallStatus": status,
                    "trialWhyStopped": why,
                    "trialStopReasonCategories": list(stop),
                    "trialStudyType": "INTERVENTIONAL",
                    "trialPrimaryPurpose": purpose,
                    "trialStartDate": date.fromisoformat(str(posted)),
                    "qualityControls": [],
                    "drugs": [
                        {"drugFromSource": name.lower(), "drugId": i}
                        for name, i in zip(drugs, drug_ids or [None] * len(drugs), strict=True)
                    ],
                    "diseases": [
                        {"diseaseFromSource": c.lower(), "diseaseId": i}
                        for c, i in zip(conditions, condition_ids or [None] * len(conditions), strict=True)
                    ],
                }
            )
        return nct

    def add_label_report(self, drug_id, disease_id, source="FDA", stage="APPROVAL"):
        rid = f"label-{len(self.reports)}"
        self.reports.append(
            {
                "id": rid,
                "origin": "DRUG_LABEL" if source == "DailyMed" else "REGULATORY_AGENCY",
                "source": source,
                "type": "INDICATION",
                "clinicalStage": stage,
                "trialPhase": None,
                "trialOverallStatus": None,
                "trialWhyStopped": None,
                "trialStopReasonCategories": [],
                "trialStudyType": None,
                "trialPrimaryPurpose": None,
                "trialStartDate": None,
                "qualityControls": [],
                "drugs": [{"drugFromSource": drug_id, "drugId": drug_id}],
                "diseases": [{"diseaseFromSource": disease_id, "diseaseId": disease_id}],
            }
        )
        self.indications.append(
            {
                "id": rid,
                "maxClinicalStage": stage,
                "clinicalReportIds": [rid],
                "diseaseId": disease_id,
                "drugId": drug_id,
            }
        )


NAME_OF = {}


def _populate() -> tuple[World, dict]:
    rng = random.Random(7)
    w = World()
    # Disease hierarchy, using real in-scope IDs so the real scope config is exercised.
    w.add_disease(PSYCH, "psychiatric disorder")
    w.add_disease(NEURO, "nervous system disorder")
    w.add_disease(ONCO, "cancer or benign tumor")
    w.add_disease(
        "MONDO_0700092",
        "neurodevelopmental disorder",
        areas=[NEURO],
        descendants=["MONDO_0005258", "MONDO_0005260", "MONDO_0100001", "HP_0001249"],
    )
    w.add_disease(
        "MONDO_0005258",
        "autism spectrum disorder",
        areas=[PSYCH, NEURO],
        parents=["MONDO_0700092"],
        descendants=["MONDO_0100001"],
        exact=["autistic spectrum disorder"],
        mesh=["D000067877"],
    )
    w.add_disease(
        "MONDO_0005260",
        "autism",
        areas=[PSYCH, NEURO],
        parents=["MONDO_0700092"],
        mesh=["D001321"],
        exact=["autistic disorder"],
    )
    w.add_disease("MONDO_0100001", "autism spectrum disorder 1", areas=[PSYCH, NEURO], parents=["MONDO_0005258"])
    w.add_disease(
        "MONDO_0007743",
        "attention deficit-hyperactivity disorder",
        areas=[PSYCH],
        exact=["ADHD", "attention deficit hyperactivity disorder"],
    )
    w.add_disease("MONDO_0010383", "fragile X syndrome", areas=[NEURO], omim=["300624"])
    w.add_disease("MONDO_0010726", "Rett syndrome", areas=[NEURO])
    w.add_disease("MONDO_0007661", "Tourette syndrome", areas=[NEURO])
    w.add_disease("MONDO_0008608", "Down syndrome", areas=[NEURO])
    w.add_disease("HP_0001249", "Intellectual disability", parents=["MONDO_0700092"])
    w.add_disease("MONDO_0002009", "major depressive disorder", areas=[PSYCH], exact=["depression"])
    w.add_disease("MONDO_0005090", "schizophrenia", areas=[PSYCH])
    w.add_disease("MONDO_0004985", "bipolar disorder", areas=[PSYCH])
    w.add_disease("MONDO_0004992", "cancer", areas=[ONCO])
    w.add_disease("MONDO_0007254", "breast cancer", areas=[ONCO])
    w.add_disease("MONDO_0004967", "acute lymphoblastic leukemia", areas=[ONCO])
    other = [f"MONDO_09000{i:02d}" for i in range(12)]
    for i, disease in enumerate(other):
        w.add_disease(disease, f"test disease {i}", areas=[NEURO if i % 2 else "MONDO_0005071"])
    w.add_disease("MONDO_0005071", "nervous system disease")

    genes = {
        "SCN2A": "ENSG00000000001",
        "GRIN2B": "ENSG00000000002",
        "CHD8": "ENSG00000000003",
        "DRD2": "ENSG00000000004",
        "HTR2A": "ENSG00000000005",
        "SLC6A4": "ENSG00000000006",
        "FMR1": "ENSG00000000007",
        "LATEGENE": "ENSG00000000008",
        "UNDATED": "ENSG00000000009",
        "NEIGHBOUR": "ENSG00000000010",
        "ONCOGENE": "ENSG00000000011",
        "SLC6A3": "ENSG00000000012",
    }
    for i in range(30):
        genes[f"G{i}"] = f"ENSG00000001{i:03d}"
    for symbol, gene in genes.items():
        pathways = ["R-HSA-1"] if symbol in ("SCN2A", "NEIGHBOUR", "GRIN2B") else ["R-HSA-2"]
        w.add_gene(gene, symbol, pathways)

    w.add_association(genes["SCN2A"], "MONDO_0005258", "gene2phenotype", 0.8, 2012)
    w.add_association(genes["GRIN2B"], "MONDO_0005258", "genomics_england", 0.7, 2014)
    w.add_association(genes["CHD8"], "MONDO_0005258", "eva", 0.9, 2013)
    w.add_association(genes["LATEGENE"], "MONDO_0005258", "gene_burden", 0.6, 2021)
    w.add_association(genes["UNDATED"], "MONDO_0005258", "orphanet", 0.8, None)
    w.add_association(genes["DRD2"], "MONDO_0005258", "clinical_precedence", 0.99, 2007)
    w.add_association(genes["FMR1"], "MONDO_0010383", "orphanet", 0.9, 2005)
    w.add_association(genes["SLC6A3"], "MONDO_0007743", "gwas_credible_sets", 0.6, 2015)

    # Named drugs, including a salt and a stereoisomer pair.
    named = [
        ("CHEMBL85", "RISPERIDONE", "APPROVAL", ("DRD2", -1)),
        ("CHEMBL1112", "ARIPIPRAZOLE", "APPROVAL", ("DRD2", 1)),
        ("CHEMBL796", "METHYLPHENIDATE", "APPROVAL", ("SLC6A3", -1)),
        ("CHEMBL87493", "FENFLURAMINE", "APPROVAL", ("HTR2A", 1)),
        ("CHEMBL197084", "TROFINETIDE", "APPROVAL", None),
        ("CHEMBL395429", "OXYTOCIN", "APPROVAL", None),
        ("CHEMBL1001", "GRININHIB", "APPROVAL", ("GRIN2B", -1)),
        ("CHEMBL1002", "GRINACT", "PHASE_2", ("GRIN2B", 1)),
        ("CHEMBL1003", "SCNBLOCK", "APPROVAL", ("SCN2A", -1)),
        ("CHEMBL1004", "CHROMATINOL", "PHASE_2", ("CHD8", 1)),
        ("CHEMBL1005", "NEIGHBOURIN", "PHASE_2", ("NEIGHBOUR", -1)),
        ("CHEMBL1006", "LATEDRUG", "PHASE_2", ("LATEGENE", -1)),
    ]
    action = {-1: "INHIBITOR", 1: "AGONIST"}
    ids: dict[str, str] = {}
    for position, (drug_id, name, stage, mech) in enumerate(named):
        inchi = "DUGOZIWVEXMGBE-UHFFFAOYSA-N" if name == "METHYLPHENIDATE" else key(position)
        w.add_drug(
            drug_id, name, inchi=inchi, stage=stage, trades=[name.title() + "x"], synonyms=[name.lower() + " base"]
        )
        ids[name] = drug_id
        if mech:
            w.mechanisms.append(
                {
                    "mechanismOfAction": "test",
                    "actionType": action[mech[1]],
                    "chemblIds": [drug_id],
                    "targets": [genes[mech[0]]],
                }
            )
    w.add_drug("CHEMBL827", "DEXMETHYLPHENIDATE", inchi="DUGOZIWVEXMGBE-CHWSQXEVSA-N", stage="APPROVAL")
    w.mechanisms.append(
        {
            "mechanismOfAction": "test",
            "actionType": "INHIBITOR",
            "chemblIds": ["CHEMBL827"],
            "targets": [genes["SLC6A3"]],
        }
    )
    w.add_drug("CHEMBL8500", "RISPERIDONE HYDROCHLORIDE", parent="CHEMBL85", inchi=key(9000))
    # Two distinct drugs sharing a trade name, which must never auto-link.
    w.add_drug("CHEMBL2001", "AMBIGUOUS ONE", trades=["sharedbrand"], inchi=key(9001))
    w.add_drug("CHEMBL2002", "AMBIGUOUS TWO", trades=["sharedbrand"], inchi=key(9002))

    psych_drugs = [f"PSYCHDRUG{i}" for i in range(24)]
    for i, name in enumerate(psych_drugs):
        w.add_drug(f"CHEMBL30{i:02d}", name, inchi=key(100 + i), stage="PHASE_3")
        ids[name] = f"CHEMBL30{i:02d}"
        w.mechanisms.append(
            {
                "mechanismOfAction": "test",
                "actionType": "INHIBITOR",
                "chemblIds": [ids[name]],
                "targets": [genes["SLC6A4"]],
            }
        )
    onco_drugs = [f"ONCODRUG{i}" for i in range(30)]
    for i, name in enumerate(onco_drugs):
        w.add_drug(f"CHEMBL40{i:02d}", name, inchi=key(200 + i), stage="PHASE_3")
        ids[name] = f"CHEMBL40{i:02d}"
        w.mechanisms.append(
            {
                "mechanismOfAction": "test",
                "actionType": "INHIBITOR",
                "chemblIds": [ids[name]],
                "targets": [genes["ONCOGENE"]],
            }
        )

    # Early trial history: psychiatric drugs in psychiatric diseases, oncology drugs very widely in cancer.
    psych_conditions = [
        ("major depressive disorder", "MONDO_0002009"),
        ("schizophrenia", "MONDO_0005090"),
        ("bipolar disorder", "MONDO_0004985"),
    ]
    for i, name in enumerate(psych_drugs):
        for condition, cid in psych_conditions[: 1 + i % 3]:
            w.add_trial(
                date(2006 + i % 6, 1 + i % 12, 15), [condition], [name], condition_ids=[cid], drug_ids=[ids[name]]
            )
    onco_conditions = [
        ("cancer", "MONDO_0004992"),
        ("breast cancer", "MONDO_0007254"),
        ("acute lymphoblastic leukemia", "MONDO_0004967"),
    ]
    onco_other = [(f"test disease {i}", d) for i, d in enumerate(other[:6])]
    for i, name in enumerate(onco_drugs):
        for condition, cid in onco_conditions + onco_other:
            w.add_trial(date(2006 + i % 6, 2, 10), [condition], [name], condition_ids=[cid], drug_ids=[ids[name]])

    # ASD before the cutoff: enough train drugs that also went through psychiatric diseases.
    for i, name in enumerate(psych_drugs[:6]):
        w.add_trial(
            date(2012 + i, 3, 1),
            ["Autism Spectrum Disorder"],
            [name],
            children=True,
            condition_ids=["MONDO_0005258"],
            drug_ids=[ids[name]],
        )
    # Positives for each development window: first ASD trial in the window, after psychiatric history.
    window = {
        6: 2015,
        7: 2015,
        8: 2016,
        9: 2016,
        10: 2016,
        11: 2017,
        12: 2017,
        13: 2018,
        14: 2018,
        15: 2018,
        16: 2019,
        17: 2019,
        18: 2020,
        19: 2020,
        20: 2020,
    }
    for i, year in window.items():
        name = psych_drugs[i]
        w.add_trial(
            date(year, 5, 1),
            ["Autistic Disorder"],
            [name],
            children=True,
            condition_ids=["MONDO_0005260"],
            drug_ids=[ids[name]],
        )

    # Risperidone and aripiprazole are ASD's known treatments, tried in schizophrenia first.
    for name, year in (("RISPERIDONE", 2004), ("ARIPIPRAZOLE", 2005)):
        w.add_trial(date(year, 1, 1), ["schizophrenia"], [name], condition_ids=["MONDO_0005090"], drug_ids=[ids[name]])
    w.add_trial(
        date(2007, 6, 1),
        ["Autism Spectrum Disorder"],
        ["Risperidone 2 mg tablets"],
        children=True,
        phases=("PHASE4",),
        condition_ids=["MONDO_0005258"],
        drug_ids=["CHEMBL85"],
        title="Risperidone for irritability in autism",
    )
    w.add_trial(
        date(2009, 6, 1),
        ["Autism"],
        ["aripiprazole"],
        children=True,
        phases=("PHASE3",),
        condition_ids=["MONDO_0005260"],
        drug_ids=["CHEMBL1112"],
        title="Aripiprazole for irritability",
    )

    # A comparator-only mention: the drug was not under test, so it must not create an edge.
    w.add_trial(
        date(2015, 9, 1),
        ["Autism Spectrum Disorder"],
        ["PSYCHDRUG21"],
        comparator=["ONCODRUG0"],
        condition_ids=["MONDO_0005258"],
        drug_ids=[ids["PSYCHDRUG21"]],
    )
    # A cancer trial in Down syndrome: Down syndrome is the population, not the treatment target.
    w.add_trial(
        date(2014, 1, 15),
        ["Down Syndrome", "Acute Lymphoblastic Leukemia"],
        ["ONCODRUG1"],
        condition_ids=["MONDO_0008608", "MONDO_0004967"],
        drug_ids=[ids["ONCODRUG1"]],
    )
    # Stopped for futility, with the outcome becoming public well after posting.
    w.add_trial(
        date(2013, 1, 1),
        ["Autism Spectrum Disorder"],
        ["OXYTOCIN"],
        status="COMPLETED",
        children=True,
        phases=("PHASE2",),
        condition_ids=["MONDO_0005258"],
        drug_ids=["CHEMBL395429"],
        title="Oxytocin for social withdrawal",
    )
    w.add_trial(
        date(2014, 1, 1),
        ["Fragile X Syndrome"],
        ["PSYCHDRUG22"],
        status="TERMINATED",
        why="Lack of efficacy",
        stop=["Negative"],
        condition_ids=["MONDO_0010383"],
        drug_ids=[ids["PSYCHDRUG22"]],
        updated=date(2019, 6, 1),
    )
    # Posted primary analyses: one positive and one negative.
    w.add_trial(
        date(2011, 1, 1),
        ["major depressive disorder"],
        ["PSYCHDRUG23"],
        condition_ids=["MONDO_0002009"],
        drug_ids=[ids["PSYCHDRUG23"]],
        p_values=["0.01"],
        results_posted=date(2013, 1, 1),
    )
    w.add_trial(
        date(2011, 6, 1),
        ["schizophrenia"],
        ["PSYCHDRUG23"],
        condition_ids=["MONDO_0005090"],
        drug_ids=[ids["PSYCHDRUG23"]],
        p_values=["0.40"],
        results_posted=date(2013, 6, 1),
    )
    # String forms the resolver must handle.
    w.add_trial(date(2019, 3, 1), ["Dravet Syndrome"], ["ZX008 0.2 or 0.8 mg/kg/day"], report=False)
    w.add_trial(
        date(2018, 3, 1),
        ["Attention Deficit Hyperactivity Disorder"],
        ["Methylphenidate"],
        comparator=["Dexmethylphenidate"],
        report=False,
    )
    w.add_trial(date(2018, 4, 1), ["Attention Deficit Hyperactivity Disorder"], ["sharedbrand"], report=False)
    w.add_trial(date(2018, 5, 1), ["Attention Deficit Hyperactivity Disorder"], ["blood samples"], report=False)
    w.add_trial(
        date(2018, 6, 1),
        ["Attention Deficit Hyperactivity Disorder"],
        ["Methylphenidate 18 mg + PSYCHDRUG0"],
        report=False,
    )
    w.add_trial(
        date(2018, 7, 1),
        ["Rett Syndrome"],
        ["TROFINETIDE"],
        condition_ids=["MONDO_0010726"],
        drug_ids=["CHEMBL197084"],
        children=True,
    )
    # A drug with no known target at any tier: not assessable, which is different from low support.
    w.add_drug("CHEMBL1007", "NOTARGETDRUG", inchi=key(9003), stage="PHASE_2")
    w.add_trial(
        date(2016, 1, 1),
        ["bipolar disorder"],
        ["NOTARGETDRUG"],
        condition_ids=["MONDO_0004985"],
        drug_ids=["CHEMBL1007"],
    )
    # A trial known only to Open Targets, to exercise the fallback path.
    w.reports.append(
        {
            "id": "nct99999999",
            "origin": "CLINICAL_TRIAL",
            "source": "ClinicalTrials.gov",
            "type": "INDICATION",
            "clinicalStage": "PHASE_1",
            "trialPhase": "PHASE1",
            "trialOverallStatus": "TERMINATED",
            "trialWhyStopped": "Sponsor decision",
            "trialStopReasonCategories": ["Business_Administrative"],
            "trialStudyType": "INTERVENTIONAL",
            "trialPrimaryPurpose": "TREATMENT",
            "trialStartDate": date(2016, 1, 1),
            "qualityControls": [],
            "drugs": [{"drugFromSource": "chromatinol", "drugId": "CHEMBL1004"}],
            "diseases": [{"diseaseFromSource": "bipolar disorder", "diseaseId": "MONDO_0004985"}],
        }
    )
    # Oxytocin is wrongly marked approved through a non-regulatory source, as in the real data.
    w.add_label_report("CHEMBL395429", "MONDO_0005258", source="TTD")

    # Approval structure across non-NDD diseases: drugs on a disease's seed gene are usually approved.
    support_drugs = 0
    for i, disease in enumerate(other):
        for j in range(8):
            drug_id = f"CHEMBL5{i:02d}{j:02d}"
            name = f"PAIRDRUG{i}X{j}"
            w.add_drug(drug_id, name, inchi=key(1000 + i * 20 + j))
            gene = genes[f"G{(i * 8 + j) % 30}"]
            w.mechanisms.append(
                {"mechanismOfAction": "test", "actionType": "INHIBITOR", "chemblIds": [drug_id], "targets": [gene]}
            )
            supported = j < 3
            if supported:
                w.add_association(gene, disease, "gene2phenotype", 0.8, 2004 + (i % 3))
                support_drugs += 1
            # Each pair has an earlier trial elsewhere, so it counts as repurposing-type.
            w.add_trial(
                date(2001 + (i % 3), 1, 1),
                ["bipolar disorder"],
                [name],
                condition_ids=["MONDO_0004985"],
                drug_ids=[drug_id],
            )
            year = 2006 + (i + j) % 6
            w.add_trial(
                date(year, 6, 1),
                [f"test disease {i}"],
                [name],
                phases=("PHASE2",),
                condition_ids=[disease],
                drug_ids=[drug_id],
            )
            approved = rng.random() < (0.8 if supported else 0.1)
            if approved:
                w.add_label_report(drug_id, disease, source="FDA")
            else:
                w.indications.append(
                    {
                        "id": f"i{drug_id}",
                        "maxClinicalStage": "PHASE_2",
                        "clinicalReportIds": [],
                        "diseaseId": disease,
                        "drugId": drug_id,
                    }
                )
    w.add_label_report("CHEMBL85", "MONDO_0005258", source="DailyMed")
    w.add_label_report("CHEMBL1112", "MONDO_0005258", source="FDA")
    w.add_label_report("CHEMBL1001", "MONDO_0004985", source="FDA")
    w.add_label_report("CHEMBL4000", "MONDO_0004992", source="FDA")
    return w, {"genes": genes, "ids": ids, "other": other}


def _write_parquet(path: Path, rows: list[dict], schema: pa.Schema) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)


STRUCT_LABEL = pa.list_(pa.struct([("label", pa.string()), ("source", pa.string())]))
SCHEMAS = {
    "drug_molecule": pa.schema(
        [
            ("id", pa.string()),
            ("name", pa.string()),
            ("inchiKey", pa.string()),
            ("parentId", pa.string()),
            ("drugType", pa.string()),
            ("canonicalSmiles", pa.string()),
            ("maximumClinicalStage", pa.string()),
            ("synonyms", STRUCT_LABEL),
            ("tradeNames", STRUCT_LABEL),
        ]
    ),
    "disease": pa.schema(
        [
            ("id", pa.string()),
            ("name", pa.string()),
            ("parents", pa.list_(pa.string())),
            ("ancestors", pa.list_(pa.string())),
            ("descendants", pa.list_(pa.string())),
            ("therapeuticAreas", pa.list_(pa.string())),
            ("exactSynonyms", pa.list_(pa.string())),
            ("relatedSynonyms", pa.list_(pa.string())),
            ("narrowSynonyms", pa.list_(pa.string())),
            ("broadSynonyms", pa.list_(pa.string())),
            ("dbXRefs", pa.list_(pa.string())),
        ]
    ),
    "target": pa.schema(
        [
            ("id", pa.string()),
            ("approvedSymbol", pa.string()),
            ("biotype", pa.string()),
            ("proteinIds", pa.list_(pa.struct([("id", pa.string()), ("source", pa.string())]))),
            (
                "pathways",
                pa.list_(
                    pa.struct([("pathwayId", pa.string()), ("pathway", pa.string()), ("topLevelTerm", pa.string())])
                ),
            ),
        ]
    ),
    "clinical_report": pa.schema(
        [
            ("id", pa.string()),
            ("origin", pa.string()),
            ("source", pa.string()),
            ("type", pa.string()),
            ("clinicalStage", pa.string()),
            ("trialPhase", pa.string()),
            ("trialOverallStatus", pa.string()),
            ("trialWhyStopped", pa.string()),
            ("trialStopReasonCategories", pa.list_(pa.string())),
            ("trialStudyType", pa.string()),
            ("trialPrimaryPurpose", pa.string()),
            ("trialStartDate", pa.date32()),
            ("qualityControls", pa.list_(pa.string())),
            ("drugs", pa.list_(pa.struct([("drugFromSource", pa.string()), ("drugId", pa.string())]))),
            ("diseases", pa.list_(pa.struct([("diseaseFromSource", pa.string()), ("diseaseId", pa.string())]))),
        ]
    ),
    "clinical_indication": pa.schema(
        [
            ("id", pa.string()),
            ("maxClinicalStage", pa.string()),
            ("clinicalReportIds", pa.list_(pa.string())),
            ("diseaseId", pa.string()),
            ("drugId", pa.string()),
        ]
    ),
    "drug_mechanism_of_action": pa.schema(
        [
            ("mechanismOfAction", pa.string()),
            ("actionType", pa.string()),
            ("chemblIds", pa.list_(pa.string())),
            ("targets", pa.list_(pa.string())),
        ]
    ),
    "interaction": pa.schema(
        [("sourceDatabase", pa.string()), ("targetA", pa.string()), ("targetB", pa.string()), ("scoring", pa.float64())]
    ),
    "association_by_datasource_direct": pa.schema(
        [
            ("diseaseId", pa.string()),
            ("targetId", pa.string()),
            ("aggregationType", pa.string()),
            ("aggregationValue", pa.string()),
            ("associationScore", pa.float64()),
            ("evidenceCount", pa.int64()),
            (
                "timeseries",
                pa.list_(
                    pa.struct(
                        [
                            ("year", pa.int32()),
                            ("associationScore", pa.float64()),
                            ("novelty", pa.float64()),
                            ("yearlyEvidenceCount", pa.int32()),
                        ]
                    )
                ),
            ),
            ("currentNovelty", pa.float64()),
        ]
    ),
    "evidence_gene2phenotype": pa.schema(
        [
            ("targetId", pa.string()),
            ("diseaseId", pa.string()),
            ("directionOnTarget", pa.string()),
            ("directionOnTrait", pa.string()),
            ("allelicRequirements", pa.list_(pa.string())),
            ("variantFunctionalConsequenceId", pa.string()),
            ("confidence", pa.string()),
            ("literature", pa.list_(pa.string())),
        ]
    ),
    "disease_phenotype": pa.schema([("disease", pa.string()), ("phenotype", pa.string())]),
    "drug_warning": pa.schema(
        [
            ("chemblIds", pa.list_(pa.string())),
            ("toxicityClass", pa.string()),
            ("country", pa.string()),
            ("warningType", pa.string()),
            ("year", pa.int32()),
        ]
    ),
    "target_safety_event": pa.schema([("targetId", pa.string()), ("event", pa.string()), ("datasource", pa.string())]),
    "openfda_significant_adverse_drug_reactions": pa.schema(
        [("chembl_id", pa.string()), ("event", pa.string()), ("count", pa.int64()), ("llr", pa.float64())]
    ),
}


def write_world(root: Path, truth_rows: list[str] | None = None) -> tuple[Settings, dict]:
    """Write configs, curation and raw data under root, and return settings pointing at them."""
    world, handles = _populate()
    genes = handles["genes"]
    configs = root / "configs"
    shutil.copytree(repo_root() / "configs", configs)
    curation = root / "curation"
    shutil.copytree(repo_root() / "curation", curation)
    # Tests adjudicate a small truth table of their own, and leave the shipped seed rows out.
    header = "group,symptom_domain,drug_name,tier,citation,date_first_known,adjudicator,status,comment\n"
    rows = truth_rows or [
        "ASD,irritability,RISPERIDONE,T1,FDA label,2006-10-06,tester,adjudicated,",
        "ASD,irritability,ARIPIPRAZOLE,T1,FDA label,2009-11-19,tester,adjudicated,",
        "ASD,social_communication,OXYTOCIN,N1,Sikich 2021,2021-10-14,tester,adjudicated,",
        "Rett,core,TROFINETIDE,T1,FDA label,2023-03-10,tester,adjudicated,",
        "ASD,core,GRININHIB,T3,seed row,,,seed_needs_adjudication,",
    ]
    (curation / "ndd_truth.csv").write_text(header + "\n".join(rows) + "\n", encoding="utf8")
    (curation / "gene_direction.csv").write_text(
        "gene_symbol,scope,mechanism,citation,curator,date,status,comment\n"
        "SCN2A,ASD,LoF,Test citation,tester,2018-07-01,adjudicated,\n",
        encoding="utf8",
    )
    data = root / "data"
    raw = data / "raw" / "opentargets" / OT
    _write_parquet(raw / "drug_molecule" / "p0.parquet", world.drugs, SCHEMAS["drug_molecule"])
    _write_parquet(raw / "disease" / "p0.parquet", world.diseases, SCHEMAS["disease"])
    _write_parquet(raw / "target" / "p0.parquet", world.genes, SCHEMAS["target"])
    _write_parquet(raw / "clinical_report" / "p0.parquet", world.reports, SCHEMAS["clinical_report"])
    _write_parquet(raw / "clinical_indication" / "p0.parquet", world.indications, SCHEMAS["clinical_indication"])
    _write_parquet(
        raw / "drug_mechanism_of_action" / "p0.parquet", world.mechanisms, SCHEMAS["drug_mechanism_of_action"]
    )
    interactions = [
        {"sourceDatabase": "intact", "targetA": genes["SCN2A"], "targetB": genes["NEIGHBOUR"], "scoring": 0.9},
        {"sourceDatabase": "reactome", "targetA": genes["CHD8"], "targetB": genes["GRIN2B"], "scoring": None},
        {"sourceDatabase": "signor", "targetA": genes["GRIN2B"], "targetB": genes["SCN2A"], "scoring": None},
        {"sourceDatabase": "intact", "targetA": genes["SLC6A4"], "targetB": genes["G0"], "scoring": 0.2},
        {"sourceDatabase": "string", "targetA": genes["SLC6A4"], "targetB": genes["SCN2A"], "scoring": 0.99},
    ]
    _write_parquet(raw / "interaction" / "p0.parquet", interactions, SCHEMAS["interaction"])
    _write_parquet(
        raw / "association_by_datasource_direct" / "p0.parquet",
        list(world.associations.values()),
        SCHEMAS["association_by_datasource_direct"],
    )
    g2p = [
        {
            "targetId": genes["GRIN2B"],
            "diseaseId": "HP_0001249",
            "directionOnTarget": "LoF",
            "directionOnTrait": "risk",
            "allelicRequirements": ["monoallelic"],
            "variantFunctionalConsequenceId": None,
            "confidence": "definitive",
            "literature": [],
        },
        {
            "targetId": genes["CHD8"],
            "diseaseId": "MONDO_0005258",
            "directionOnTarget": "LoF",
            "directionOnTrait": "risk",
            "allelicRequirements": ["monoallelic"],
            "variantFunctionalConsequenceId": None,
            "confidence": "definitive",
            "literature": [],
        },
    ]
    _write_parquet(raw / "evidence_gene2phenotype" / "p0.parquet", g2p, SCHEMAS["evidence_gene2phenotype"])
    phenotypes = [
        {"disease": "MONDO_0010383", "phenotype": "HP_1"},
        {"disease": "MONDO_0010383", "phenotype": "HP_2"},
        {"disease": "MONDO_0005258", "phenotype": "HP_1"},
        {"disease": "MONDO_0005258", "phenotype": "HP_2"},
        {"disease": "MONDO_0005258", "phenotype": "HP_3"},
    ]
    _write_parquet(raw / "disease_phenotype" / "p0.parquet", phenotypes, SCHEMAS["disease_phenotype"])
    warnings = [
        {
            "chemblIds": ["CHEMBL85"],
            "toxicityClass": "cardiotoxicity",
            "country": "US",
            "warningType": "Black Box Warning",
            "year": 2005,
        }
    ]
    _write_parquet(raw / "drug_warning" / "p0.parquet", warnings, SCHEMAS["drug_warning"])
    _write_parquet(
        raw / "target_safety_event" / "p0.parquet",
        [{"targetId": genes["DRD2"], "event": "cardiac event", "datasource": "test"}],
        SCHEMAS["target_safety_event"],
    )
    _write_parquet(
        raw / "openfda_significant_adverse_drug_reactions" / "p0.parquet",
        [{"chembl_id": "CHEMBL85", "event": "weight increased", "count": 10, "llr": 50.0}],
        SCHEMAS["openfda_significant_adverse_drug_reactions"],
    )

    historical = data / "raw" / "opentargets_mechanism" / "22.11" / "mechanismOfAction"
    old = [m for m in world.mechanisms if "CHEMBL1006" not in m["chemblIds"]]
    _write_parquet(historical / "p0.parquet", old, SCHEMAS["drug_mechanism_of_action"])

    trials_path = data / "raw" / "ctgov" / "2026-11-03" / "subset.jsonl.gz"
    trials_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(trials_path, "wt", encoding="utf8") as handle:
        for study in world.trials:
            handle.write(json.dumps(study) + "\n")

    def ensp(symbol: str) -> str:
        return f"9606.ENSP{genes[symbol][-6:]}"

    string_rows = [
        ("SCN2A", "NEIGHBOUR", 700, 300, 900),
        ("SCN2A", "GRIN2B", 500, 0, 900),
        ("GRIN2B", "CHD8", 0, 600, 0),
        ("SLC6A4", "G0", 100, 100, 999),  # below the threshold once text mining is ignored
        ("DRD2", "HTR2A", 800, 0, 0),
    ]
    for version, spec_name in (
        ("11.5", "9606.protein.physical.links.detailed.v11.5.txt.gz"),
        ("12.5", "9606.protein.physical.links.detailed.v12.5.txt.gz"),
    ):
        path = data / "raw" / "string" / version / spec_name
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf8") as handle:
            handle.write("protein1 protein2 experimental database textmining combined_score\n")
            for a, b, exp, db, text in string_rows:
                handle.write(f"{ensp(a)} {ensp(b)} {exp} {db} {text} 900\n")

    drugcentral = data / "raw" / "drugcentral" / "2027" / "drug.target.interaction.tsv.gz"
    drugcentral.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(drugcentral, "wt", encoding="utf8", newline="") as handle:
        handle.write(
            "DRUG_NAME\tSTRUCT_ID\tTARGET_NAME\tTARGET_CLASS\tACCESSION\tGENE\tSWISSPROT\tACT_VALUE\tACT_UNIT\tACT_TYPE\tACT_COMMENT\tACT_SOURCE\tRELATION\tMOA\tMOA_SOURCE\tACT_SOURCE_URL\tMOA_SOURCE_URL\tACTION_TYPE\tTDL\tORGANISM\n"
        )
        handle.write(
            "trofinetide\t1\tT\tC\tP000011\tONCOGENE\tS\t7.5\t\tKi\t\tTEST\t=\t\t\t\t\t\tTchem\tHomo sapiens\n"
        )
        handle.write(
            "oxytocin\t2\tT\tC\tP000006\tSLC6A4|DRD2\tS\t\t\t\t\tTEST\t\t1\t\t\t\tAGONIST\tTclin\tHomo sapiens\n"
        )
        handle.write("oxytocin\t2\tT\tC\tX\tMOUSEGENE\tS\t\t\t\t\tTEST\t\t1\t\t\t\tAGONIST\tTclin\tMus musculus\n")

    gencc = data / "raw" / "gencc" / "2026-11-04" / "gencc-submissions.tsv"
    gencc.parent.mkdir(parents=True, exist_ok=True)
    gencc.write_text(
        "uuid\tgene_curie\tgene_symbol\tdisease_curie\tdisease_title\tclassification_title\tmoi_title\tsubmitter_title\tsubmitted_as_date\n"
        "u1\tHGNC:1\tCHD8\tMONDO:0005258\tautism\tDefinitive\tAD\tTest\t2015-03-30 13:31:56\n"
        "u2\tHGNC:2\tG5\tMONDO:0005258\tautism\tLimited\tAD\tTest\t2015-03-30 13:31:56\n"
        "u3\tHGNC:3\tUNKNOWNGENE\tMONDO:0005258\tautism\tDefinitive\tAD\tTest\t2015-03-30 13:31:56\n",
        encoding="utf8",
    )
    sysndd = data / "raw" / "sysndd" / "2026-11-04" / "entities.json"
    sysndd.parent.mkdir(parents=True, exist_ok=True)
    sysndd.write_text(
        json.dumps(
            [
                {
                    "entity_id": 1,
                    "symbol": "FMR1",
                    "disease_ontology_id_version": "OMIM:300624",
                    "disease_ontology_name": "Fragile X",
                    "ndd_phenotype_word": "Yes",
                    "entry_date": "2013-02-20",
                    "category": "Definitive",
                },
                {
                    "entity_id": 2,
                    "symbol": "G6",
                    "disease_ontology_id_version": "OMIM:111111",
                    "disease_ontology_name": "Unmapped",
                    "ndd_phenotype_word": "Yes",
                    "entry_date": "2014-02-20",
                    "category": "Moderate",
                },
                {
                    "entity_id": 3,
                    "symbol": "G7",
                    "disease_ontology_id_version": "OMIM:222222",
                    "disease_ontology_name": "Heart",
                    "ndd_phenotype_word": "No",
                    "entry_date": "2014-02-20",
                    "category": "Definitive",
                },
            ]
        ),
        encoding="utf8",
    )
    settings = Settings(config_dir=configs, curation_dir=curation, data_root=data)
    return settings, {**handles, "world": world, "trials_path": trials_path}


def run_pipeline(settings: Settings, trials_path: Path) -> dict:
    """Run every stage from staged tables to the ledger, in order."""
    from repositioner.biology.associations import build_associations, build_curated_associations
    from repositioner.biology.direction import build_direction
    from repositioner.biology.networks import build_gene_links
    from repositioner.biology.targets import build_drug_entities, build_drug_targets
    from repositioner.graph.ledger import build_ledger
    from repositioner.ingest import others
    from repositioner.ingest.ctgov import ingest_ctgov
    from repositioner.ingest.opentargets import stage_historical_mechanisms, stage_opentargets
    from repositioner.resolve.conditions import resolve_conditions
    from repositioner.resolve.drugs import resolve_drugs
    from repositioner.trials.evidence import build_trial_evidence
    from repositioner.trials.truth import build_global_labels, build_truth

    results = {
        "opentargets": stage_opentargets(settings),
        "mechanisms": stage_historical_mechanisms(settings),
        "ctgov": ingest_ctgov(settings, trials_path),
        "drugcentral": others.stage_drugcentral(settings),
        "string_11_5": others.stage_string(settings, "11.5"),
        "string_12_5": others.stage_string(settings, "12.5"),
        "gencc": others.stage_gencc(settings),
        "sysndd": others.stage_sysndd(settings),
    }
    results["drugs"] = resolve_drugs(settings)
    results["conditions"] = resolve_conditions(settings)
    results["truth"] = build_truth(settings)
    results["evidence"] = build_trial_evidence(settings)
    results["labels"] = build_global_labels(settings)
    results["associations"] = build_associations(settings)
    results["curated"] = build_curated_associations(settings)
    results["entities"] = build_drug_entities(settings)
    results["targets"] = build_drug_targets(settings)
    results["links"] = build_gene_links(settings)
    results["direction"] = build_direction(settings)
    results["ledger"] = build_ledger(settings)
    return results
