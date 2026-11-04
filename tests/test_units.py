"""Unit tests for pure logic: normalisation, roles, outcomes, parsing and metrics."""

from __future__ import annotations

import math
import re
from datetime import date

import numpy as np
import pytest

from repositioner.biology.associations import harmonic_score, overall_score
from repositioner.biology.direction import CONCORDANT, DISCORDANT, UNKNOWN, concordance
from repositioner.biology.targets import action_sign
from repositioner.evaluate import metrics as m
from repositioner.ingest.ctgov import parse_p_value, parse_partial_date, parse_study
from repositioner.models.registry import support_tier
from repositioner.resolve.normalize import (
    code_tokens,
    is_non_drug,
    is_placebo_like,
    norm_basic,
    norm_clean,
    norm_condition,
    split_combination,
    squash,
)
from repositioner.resolve.roles import arm_role, stage_label
from repositioner.trials.outcome import (
    ADMINISTRATIVE_STOP,
    NEGATIVE,
    POSITIVE,
    SAFETY_STOP,
    from_primary_analyses,
    from_stop_categories,
    trial_outcome,
)
from repositioner.trials.outcome import (
    UNKNOWN as OUTCOME_UNKNOWN,
)


class TestNormalise:
    def test_clean_removes_dose_form_and_salt(self):
        assert norm_clean("Risperidone 2 mg tablets") == "risperidone"
        assert norm_clean("Methylphenidate Hydrochloride Extended-Release") == "methylphenidate"
        assert norm_clean("Oxytocin (Syntocinon) nasal spray") == "oxytocin"

    def test_basic_keeps_the_words(self):
        assert norm_basic("  Risperidone®  2 MG ") == "risperidone 2 mg"

    def test_squash_ignores_separators(self):
        assert squash("GTX-102") == squash("gtx 102") == "gtx102"

    def test_code_tokens(self):
        assert code_tokens("ZX008 0.2 or 0.8 mg/kg/day") == ["zx008"]
        assert "ctx1301" in code_tokens("CTX-1301 - dexmethylphenidate 37.5mg")
        assert code_tokens("risperidone") == []

    def test_split_combination(self):
        assert split_combination("drug a + drug b") == ["drug a", "drug b"]
        assert split_combination("drug a and drug b") == ["drug a", "drug b"]
        assert split_combination("single drug") == ["single drug"]

    def test_placebo_and_non_drug(self):
        assert is_placebo_like("Matching Placebo")
        assert not is_placebo_like("risperidone")
        assert is_non_drug("blood samples")
        assert is_non_drug("Whole-exome sequencing")
        assert is_non_drug("Mesenchymal stem cells")
        assert not is_non_drug("risperidone")

    def test_condition_normalisation_keeps_words_whole(self):
        assert norm_condition("Autism Spectrum Disorder (ASD)") == "autism spectrum disorder"


class TestRoles:
    def test_experimental_wins(self):
        types = {"a": "EXPERIMENTAL", "b": "ACTIVE_COMPARATOR"}
        assert arm_role(["a", "b"], types) == "experimental"

    def test_comparator_only(self):
        assert arm_role(["b"], {"b": "ACTIVE_COMPARATOR"}) == "comparator"
        assert arm_role(["p"], {"p": "PLACEBO_COMPARATOR"}) == "comparator"

    def test_no_arm_link_is_unknown(self):
        assert arm_role([], {}) == "unknown"

    def test_other_arm(self):
        assert arm_role(["o"], {"o": "OTHER"}) == "other"

    def test_stage_labels(self):
        assert stage_label(["PHASE1", "PHASE2"]) == "PHASE_1_2"
        assert stage_label(["PHASE2", "PHASE3"]) == "PHASE_2_3"
        assert stage_label(["PHASE4"]) == "PHASE_4"
        assert stage_label(["NA"]) == "NOT_APPLICABLE"
        assert stage_label([]) == "UNKNOWN"


class TestOutcome:
    def test_completed_is_never_positive(self):
        outcome, source, known = trial_outcome([], None, [], "COMPLETED", None, date(2020, 1, 1), date(2019, 1, 1))
        assert (outcome, source, known) == (OUTCOME_UNKNOWN, "none", None)

    def test_posted_results_outrank_everything(self):
        outcome, source, known = trial_outcome(
            [0.01], 0, ["Negative"], "TERMINATED", date(2015, 1, 1), date(2016, 1, 1), None
        )
        assert (outcome, source, known) == (POSITIVE, "posted_results", date(2015, 1, 1))

    def test_all_primary_analyses_fail(self):
        assert from_primary_analyses([0.2, 0.5]) == NEGATIVE
        assert from_primary_analyses([0.2, 0.04]) == POSITIVE
        assert from_primary_analyses([None]) is None

    def test_stop_categories(self):
        assert from_stop_categories(["Negative"]) == NEGATIVE
        assert from_stop_categories(["Safety_Sideeffects", "Negative"]) == SAFETY_STOP
        assert from_stop_categories(["Insufficient_Enrollment"]) == ADMINISTRATIVE_STOP
        assert from_stop_categories([]) is None

    def test_outcome_is_dated_so_folds_can_censor_it(self):
        outcome, _, known = trial_outcome([], None, ["Negative"], "TERMINATED", None, date(2019, 6, 1), None)
        assert outcome == NEGATIVE and known == date(2019, 6, 1)


class TestParsing:
    def test_partial_dates_take_the_end_of_the_period(self):
        assert parse_partial_date("2018") == date(2018, 12, 31)
        assert parse_partial_date("2020-02") == date(2020, 2, 29)
        assert parse_partial_date("2021-05-03") == date(2021, 5, 3)
        assert parse_partial_date(None) is None
        assert parse_partial_date("not a date") is None

    def test_p_values(self):
        assert parse_p_value("0.03") == pytest.approx(0.03)
        assert parse_p_value("< 0.05") < 0.05
        assert parse_p_value(">0.05") == pytest.approx(0.05)
        assert parse_p_value(".012") == pytest.approx(0.012)
        assert parse_p_value("N/A") is None
        assert parse_p_value(None) is None

    def test_parse_handles_a_minimal_record(self):
        rows = parse_study({"protocolSection": {"identificationModule": {"nctId": "NCT1"}}})
        assert rows["trials"][0]["nct_id"] == "NCT1"
        assert rows["interventions"] == [] and rows["arms"] == [] and rows["conditions"] == []

    def test_only_primary_outcomes_feed_analyses(self):
        study = {
            "protocolSection": {"identificationModule": {"nctId": "NCT1"}},
            "resultsSection": {
                "outcomeMeasuresModule": {
                    "outcomeMeasures": [
                        {"type": "PRIMARY", "title": "a", "analyses": [{"pValue": "0.2"}]},
                        {"type": "SECONDARY", "title": "b", "analyses": [{"pValue": "0.01"}]},
                    ]
                }
            },
        }
        analyses = parse_study(study)["primary_analyses"]
        assert [row["outcome_title"] for row in analyses] == ["a"]


class TestScoresAndDirection:
    def test_harmonic_matches_a_real_open_targets_row(self):
        # DRD2 and ASD in Open Targets 26.09: published overall score 0.7234.
        sources = {"clinical_precedence": 0.9963, "gwas_credible_sets": 0.6913, "impc": 0.7119, "europepmc": 0.3989}
        weights = {"impc": 0.2, "europepmc": 0.2}
        assert overall_score(sources, weights) == pytest.approx(0.7234, abs=1e-3)

    def test_removing_clinical_evidence_lowers_the_score(self):
        sources = {"clinical_precedence": 0.9963, "gwas_credible_sets": 0.6913}
        assert overall_score(sources, {}, exclude=["clinical_precedence"]) < overall_score(sources, {})

    def test_harmonic_empty(self):
        assert harmonic_score([]) == 0

    def test_action_signs(self):
        assert action_sign("INHIBITOR") == -1
        assert action_sign("POSITIVE ALLOSTERIC MODULATOR") == 1
        assert action_sign("GATING INHIBITOR") == -1
        assert action_sign("BINDING AGENT") == 0
        assert action_sign(None) == 0

    def test_concordance(self):
        assert concordance(1, "LoF") == CONCORDANT
        assert concordance(-1, "LoF") == DISCORDANT
        assert concordance(-1, "GoF") == CONCORDANT
        assert concordance(1, "GoF") == DISCORDANT
        assert concordance(0, "LoF") == UNKNOWN
        assert concordance(1, None) == UNKNOWN

    def test_support_tiers_follow_the_kind_of_evidence(self):
        assert support_tier(False, 0.0, "unknown", False, True) == "not_assessable"
        assert support_tier(True, 0.8, "concordant", False, False) == "S-A"
        assert support_tier(True, 0.8, "unknown", False, False) == "S-B"
        assert support_tier(True, 0.0, "discordant", False, False) == "caution"
        assert support_tier(True, 0.0, "unknown", True, True) == "S-C"

    def test_network_tier_only_ships_after_gate_3(self):
        assert support_tier(True, 0.0, "unknown", True, False) == "low"


class TestMetrics:
    labels = np.array([1, 1, 0, 0, 0], dtype=bool)

    def test_auroc_perfect_and_reversed(self):
        assert m.auroc(self.labels, np.array([5, 4, 3, 2, 1.0])) == 1.0
        assert m.auroc(self.labels, np.array([1, 2, 3, 4, 5.0])) == 0.0

    def test_auroc_ties_count_half(self):
        assert m.auroc(self.labels, np.ones(5)) == 0.5

    def test_auroc_undefined_with_one_class(self):
        assert math.isnan(m.auroc(np.ones(3, dtype=bool), np.arange(3.0)))

    def test_nan_scores_rank_last(self):
        scores = np.array([np.nan, 5, 4, 3, 2.0])
        assert m.auroc(np.array([0, 1, 1, 0, 0], dtype=bool), scores) == 1.0

    def test_average_precision(self):
        assert m.average_precision(self.labels, np.array([5, 4, 3, 2, 1.0])) == pytest.approx(1.0)
        # Positives at ranks 1 and 3: (1/1 + 2/3) / 2.
        assert m.average_precision(self.labels, np.array([5, 3, 4, 2, 1.0])) == pytest.approx((1 + 2 / 3) / 2)

    def test_hits_and_enrichment(self):
        scores = np.array([5, 1, 4, 3, 2.0])
        assert m.hits_at(self.labels, scores, 1) == 1
        assert m.hits_at(self.labels, scores, 5) == 2
        assert m.enrichment_factor(self.labels, scores, 0.2) == pytest.approx(1 / 0.4)

    def test_risk_ratio_against_a_probe_value(self):
        flag = np.array([True] * 234 + [False] * 4436)
        labels = np.array([True] * 52 + [False] * 182 + [True] * 256 + [False] * 4180)
        result = m.risk_ratio(flag, labels)
        assert result["rr"] == pytest.approx(3.85, abs=0.01)
        assert result["low"] == pytest.approx(2.95, abs=0.01)
        assert result["high"] == pytest.approx(5.03, abs=0.01)

    def test_risk_ratio_with_no_events(self):
        assert m.risk_ratio(np.array([True, False]), np.array([False, False]))["rr"] is None

    def test_within_group_auroc_ignores_single_class_groups(self):
        labels = np.array([1, 0, 1, 1], dtype=bool)
        result = m.within_group_auroc(labels, np.array([2, 1, 1, 2.0]), ["a", "a", "b", "b"])
        assert result == {"mean": 1.0, "n_groups": 1, "values": [1.0]}

    def test_benjamini_hochberg(self):
        adjusted = m.benjamini_hochberg([0.01, 0.04, 0.03, 0.2])
        assert adjusted == pytest.approx([0.04, 0.0533, 0.0533, 0.2], abs=1e-3)

    def test_hanley_mcneil_matches_the_plan(self):
        assert 1.96 * m.hanley_mcneil_se(0.9, 61, 6800) == pytest.approx(0.05, abs=0.01)
        assert 1.96 * m.hanley_mcneil_se(0.9, 6, 6800) == pytest.approx(0.16, abs=0.01)

    def test_kappa(self):
        assert m.cohen_kappa(["a", "b"], ["a", "b"]) == 1.0
        assert m.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
        assert m.cohen_kappa([], []) is None

    def test_paired_bootstrap_detects_a_better_score(self):
        rng = np.random.default_rng(1)
        labels = rng.random(400) < 0.2
        good = labels + rng.normal(0, 0.2, 400)
        bad = rng.normal(0, 1, 400)
        result = m.paired_bootstrap_difference(lambda y, s: m.auroc(y, s), labels, good, bad, samples=50)
        assert result["difference"] > 0.3 and result["low"] > 0

    def test_permutation_p(self):
        assert m.permutation_p_mean_percentile(np.array([0.99, 0.98, 0.97]), 1000) < 0.01
        assert m.permutation_p_mean_percentile(np.array([0.5, 0.5, 0.5]), 1000) > 0.2


class TestRegressions:
    """Bugs the feasibility probe actually hit."""

    def test_tic_pattern_does_not_match_autistic(self):
        from repositioner.config import Settings, repo_root

        settings = Settings(config_dir=repo_root() / "configs", curation_dir=repo_root() / "curation")
        tourette = re.compile(settings.scope.groups["Tourette"].strict_text, re.I)
        assert not tourette.search("autistic disorder")
        assert tourette.search("tic disorder")
        assert tourette.search("Tourette Syndrome")
        assert tourette.search("motor tics")

    def test_symptom_domain_does_not_fire_inside_autistic(self):
        from repositioner.config import Settings, repo_root
        from repositioner.resolve.conditions import symptom_domains

        settings = Settings(config_dir=repo_root() / "configs", curation_dir=repo_root() / "curation")
        patterns = {name: re.compile(p, re.I) for name, p in settings.scope.symptom_domains.items()}
        assert "tics" not in symptom_domains("Autistic disorder in children", patterns)
        assert "tics" in symptom_domains("Vocal tics in Tourette syndrome", patterns)
        assert "seizures" in symptom_domains("Reduction of seizures", patterns)

    def test_scope_covers_every_group_with_an_id_or_pseudo_id(self):
        from repositioner.config import Settings, repo_root

        settings = Settings(config_dir=repo_root() / "configs", curation_dir=repo_root() / "curation")
        for name, group in settings.scope.groups.items():
            assert group.root_ids or group.pseudo_id, name


class TestDictionaryOnNoisySynonyms:
    """Measured on the real drug table: synonym lists name other drugs, and combinations list both of their parts."""

    @staticmethod
    def _dictionary():
        from repositioner.resolve.dictionary import DrugDictionary, DrugRecord

        dictionary = DrugDictionary()
        for drug_id, name, entity, labels in (
            ("C1", "CISPLATIN", "E1", ["Cisplatin", "Platinol"]),
            ("C2", "CARBOPLATIN", "E2", ["Carboplatin", "cisplatin"]),
            ("C3", "LOPINAVIR", "E3", ["lopinavir", "lopinavir/ritonavir"]),
            ("C4", "RITONAVIR", "E4", ["ritonavir", "lopinavir/ritonavir"]),
            ("C5", "CHOLECALCIFEROL", "E5", ["vitamin d"]),
            ("C6", "ERGOCALCIFEROL", "E6", ["vitamin d"]),
        ):
            dictionary.add(DrugRecord(drug_id, name, drug_id, entity, "Small molecule"), [name, *labels])
        return dictionary

    def test_a_preferred_name_beats_a_synonym_on_another_drug(self):
        dictionary = self._dictionary()
        assert dictionary.lookup("cisplatin") == ("C1", "E1")
        assert not dictionary.is_ambiguous("cisplatin")

    def test_a_shared_synonym_with_no_owner_stays_ambiguous(self):
        dictionary = self._dictionary()
        assert dictionary.lookup("vitamin d") is None
        assert dictionary.is_ambiguous("vitamin d")
        assert "vitamin d" in dictionary.ambiguous_keys

    def test_a_combination_listed_under_its_parts_resolves_to_both(self):
        from repositioner.resolve.drugs import DrugResolver

        status, links = DrugResolver(self._dictionary()).resolve("Lopinavir/Ritonavir")
        assert status == "resolved"
        assert {link.pharm_entity for link in links} == {"E3", "E4"}

    def test_a_noisy_synonym_on_a_third_drug_loses_to_the_words_of_the_mention(self):
        from repositioner.resolve.dictionary import DrugRecord
        from repositioner.resolve.drugs import DrugResolver

        dictionary = self._dictionary()
        dictionary.add(DrugRecord("C7", "SAQUINAVIR", "C7", "E7", "Small molecule"), ["lopinavir/ritonavir"])
        status, links = DrugResolver(dictionary).resolve("Lopinavir/Ritonavir")
        assert status == "resolved"
        assert {link.pharm_entity for link in links} == {"E3", "E4"}

    def test_plural_placebo_is_placebo(self):
        from repositioner.resolve.normalize import is_placebo_like

        assert is_placebo_like("Placebos")


class TestReadingNamesInsideMentions:
    @staticmethod
    def _resolver():
        from repositioner.resolve.dictionary import DrugDictionary, DrugRecord
        from repositioner.resolve.drugs import DrugResolver

        dictionary = DrugDictionary()
        for drug_id, name, entity in (
            ("A1", "BUPIVACAINE", "E1"),
            ("A2", "ABIRATERONE", "E2"),
            ("A3", "ABIRATERONE ACETATE", "E3"),
            ("A4", "CALCIUM", "E4"),
            ("A5", "RISPERIDONE", "E5"),
            ("A6", "OLANZAPINE", "E6"),
            ("A7", "GEMCITABINE", "E7"),
            ("A8", "CISPLATIN", "E8"),
        ):
            dictionary.add(DrugRecord(drug_id, name, drug_id, entity, "Small molecule"), [name])
        return DrugResolver(dictionary)

    def test_a_name_inside_a_free_text_mention_is_found(self):
        status, links = self._resolver().resolve("Wound infiltration by Bupivacaine")
        assert status == "resolved" and [(link.pharm_entity, link.tier) for link in links] == [("E1", "token")]

    def test_every_drug_in_a_head_to_head_mention_is_found(self):
        _, links = self._resolver().resolve("risperidone versus olanzapine at week 8")
        assert {link.pharm_entity for link in links} == {"E5", "E6"}

    def test_the_longest_name_wins_because_an_ester_is_its_own_entity(self):
        _, links = self._resolver().resolve("Stage 1 Group 1: abiraterone acetate")
        assert [link.pharm_entity for link in links] == ["E3"]

    def test_an_everyday_word_does_not_count_inside_a_longer_mention(self):
        assert self._resolver().resolve("calcium rich diet")[0] == "unresolved"

    def test_a_negated_mention_names_no_drug(self):
        assert self._resolver().resolve("No bupivacaine injection")[0] == "unresolved"

    def test_a_mentions_own_words_beat_the_trial_mesh_list(self):
        _, links = self._resolver().resolve("Epidural bupivacaine group", mesh_terms=["Risperidone"])
        assert [link.pharm_entity for link in links] == ["E1"]

    def test_all_other_names_count_because_they_can_list_a_regimen(self):
        status, links = self._resolver().resolve("Chemotherapy regimen", other_names=["Gemcitabine", "Cisplatin"])
        assert status == "resolved"
        assert {link.pharm_entity for link in links} == {"E7", "E8"}


class TestConditionRole:
    @staticmethod
    def _scope(ndd: set[str], tumour: set[str], manifests: set[str] = frozenset()):
        class Scope:
            def is_ndd(self, disease):
                return disease in ndd

            def tumours_are_manifestation(self, disease):
                return disease in manifests

            def therapeutic_area_names(self, disease):
                return {"cancer or benign tumor"} if disease in tumour else {"nervous system disorder"}

        return Scope()

    def test_an_ndd_beside_a_cancer_is_the_population(self):
        from repositioner.resolve.conditions import condition_role

        scope = self._scope({"DOWN"}, {"ALL"})
        assert condition_role("DOWN", {"DOWN", "ALL"}, scope) == "population"
        assert condition_role("ALL", {"DOWN", "ALL"}, scope) == "target"

    def test_an_ndd_filed_under_tumours_does_not_count_as_its_own_cancer(self):
        from repositioner.resolve.conditions import condition_role

        scope = self._scope({"TSC"}, {"TSC"})
        assert condition_role("TSC", {"TSC"}, scope) == "target"

    def test_a_tumour_that_is_part_of_the_disease_leaves_it_a_target(self):
        from repositioner.resolve.conditions import condition_role

        scope = self._scope({"TSC"}, {"TSC", "SEGA"}, {"TSC"})
        assert condition_role("TSC", {"TSC", "SEGA"}, scope) == "target"
