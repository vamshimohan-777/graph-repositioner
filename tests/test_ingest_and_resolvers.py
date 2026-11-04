"""Downloads, licence checks, source parsers, and the optional PubChem and LLM paths."""

from __future__ import annotations

import gzip
import io
import json
import sqlite3
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from repositioner.config import repo_root
from repositioner.dbutil import connect, read_parquet
from repositioner.ingest import others, snapshot
from repositioner.ingest.ctgov import ingest_ctgov, iter_studies
from repositioner.resolve.dictionary import DrugDictionary, DrugRecord
from repositioner.resolve.drugs import DrugResolver
from repositioner.resolve.sssom import Mapping, read_sssom, write_sssom

SAMPLE = repo_root() / "tests" / "fixtures" / "ctgov_real_sample.jsonl.gz"


def rows(path):
    con = connect()
    cursor = con.execute(f"SELECT * FROM {read_parquet(path)}")
    columns = [c[0] for c in cursor.description]
    return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]


def valid_parquet() -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    buffer = io.BytesIO()
    pq.write_table(pa.table({"a": [1]}), buffer)
    return buffer.getvalue()


class TestLicences:
    def test_out_of_profile_source_is_refused(self, real_settings):
        with pytest.raises(snapshot.LicenceError, match="not allowed"):
            snapshot.assert_allowed(real_settings, "disgenet", "commercial_safe")
        snapshot.assert_allowed(real_settings, "disgenet", "academic")

    def test_excluded_sources_stay_out_of_the_default_profile(self, real_settings):
        allowed = real_settings.allowed_sources("commercial_safe")
        assert not allowed & {"disgenet", "sfari", "cto", "omim"}
        for name in allowed:
            assert real_settings.sources.sources[name].commercial_ok, name

    def test_share_alike_is_recorded(self, real_settings):
        assert real_settings.sources.sources["chembl"].share_alike
        assert real_settings.sources.sources["drugcentral"].share_alike

    def test_manual_sources_cannot_be_downloaded(self, real_settings):
        with pytest.raises(snapshot.SnapshotError, match="manual"):
            snapshot.snapshot_source(real_settings, "disgenet", profile="academic")


class TestDownloads:
    def test_download_hashes_and_replaces_atomically(self, tmp_path):
        source = tmp_path / "source.bin"
        source.write_bytes(b"hello")
        digest, size = snapshot.download(source.as_uri(), tmp_path / "out" / "file.bin", retries=1, sleep=0)
        assert size == 5 and digest == snapshot.sha256_file(source)

    def test_truncated_parquet_is_rejected(self, tmp_path):
        source = tmp_path / "bad.parquet"
        source.write_bytes(valid_parquet()[:-10])
        target = tmp_path / "out.parquet"
        with pytest.raises(snapshot.SnapshotError, match="failed to download"):
            snapshot.download(source.as_uri(), target, retries=1, sleep=0)
        assert not target.exists() and not target.with_name(target.name + ".part").exists()

    def test_valid_parquet_is_accepted(self, tmp_path):
        source = tmp_path / "good.parquet"
        source.write_bytes(valid_parquet())
        snapshot.download(source.as_uri(), tmp_path / "out.parquet", retries=1, sleep=0)
        assert (tmp_path / "out.parquet").exists()

    def test_empty_listing_is_retried(self, monkeypatch):
        pages = [b"<html></html>", b'<a href="part-1.parquet">x</a><a href="?C=N">y</a><a href="/up/">z</a>']

        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr(snapshot, "_request", lambda url, timeout=60: Response(pages.pop(0)))
        assert snapshot.list_parquet("http://example.invalid/d", retries=3, sleep=0) == ["part-1.parquet"]

    def test_listing_gives_up(self, monkeypatch):
        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr(snapshot, "_request", lambda url, timeout=60: Response(b"nothing"))
        with pytest.raises(snapshot.SnapshotError, match="no Parquet"):
            snapshot.list_parquet("http://example.invalid/d", retries=2, sleep=0)

    def test_snapshot_records_a_manifest_and_verify_catches_tampering(self, real_settings, tmp_path):
        source = tmp_path / "gencc.tsv"
        source.write_text("a\tb\n", encoding="utf8")
        version = real_settings.current_version("gencc")
        real_settings.sources.sources["gencc"].versions[version].files[0].url = source.as_uri()
        manifest = snapshot.snapshot_source(real_settings, "gencc")
        entry = manifest["files"]["gencc-submissions.tsv"]
        assert entry["sha256"] == snapshot.sha256_file(source)
        assert manifest["licence"] == "CC0-1.0"
        assert snapshot.verify_snapshot(real_settings, "gencc") == []
        (real_settings.paths.raw("gencc", version) / "gencc-submissions.tsv").write_text("changed", encoding="utf8")
        assert "hash mismatch" in snapshot.verify_snapshot(real_settings, "gencc")[0]

    def test_second_snapshot_skips_recorded_files(self, real_settings, tmp_path):
        source = tmp_path / "gencc.tsv"
        source.write_text("a\tb\n", encoding="utf8")
        version = real_settings.current_version("gencc")
        real_settings.sources.sources["gencc"].versions[version].files[0].url = source.as_uri()
        first = snapshot.snapshot_source(real_settings, "gencc")
        source.unlink()
        second = snapshot.snapshot_source(real_settings, "gencc")
        assert first["files"] == second["files"]

    def test_directory_snapshot(self, real_settings, tmp_path, monkeypatch):
        version = "22.11"
        spec = real_settings.sources.sources["opentargets_mechanism"].versions[version]
        base = tmp_path / "base" / "mechanismOfAction"
        base.mkdir(parents=True)
        (base / "part-0.parquet").write_bytes(valid_parquet())
        spec.directory_base = (tmp_path / "base").as_uri()
        monkeypatch.setattr(snapshot, "list_parquet", lambda url: ["part-0.parquet"])
        manifest = snapshot.snapshot_source(real_settings, "opentargets_mechanism", version)
        assert "mechanismOfAction/part-0.parquet" in manifest["files"]

    def test_register_local(self, real_settings, tmp_path):
        local = tmp_path / "labels.csv"
        local.write_text("x", encoding="utf8")
        manifest = snapshot.register_local(real_settings, "cto", "manual", "labels.csv", local)
        assert manifest["files"]["labels.csv"]["url"] == "local:labels.csv"
        assert snapshot.verify_snapshot(real_settings, "cto", "manual") == []

    def test_verify_without_a_manifest(self, real_settings):
        assert "no manifest" in snapshot.verify_snapshot(real_settings, "gencc")[0]


class TestRealRegistrySample:
    """Real ClinicalTrials.gov records, so the parser is tested against the true shape."""

    def test_parses_every_record(self, real_settings):
        counts = ingest_ctgov(real_settings, SAMPLE, interventional_only=False)
        total = sum(1 for _ in iter_studies(SAMPLE))
        assert counts["trials"] == total and total >= 10
        assert counts["interventions"] > 0 and counts["arms"] > 0 and counts["conditions"] > 0

    def test_real_fields_are_populated(self, real_settings):
        ingest_ctgov(real_settings, SAMPLE, interventional_only=False)
        staged = real_settings.paths.staged("ctgov", real_settings.current_version("ctgov"))
        trials = rows(staged / "trials.parquet")
        assert all(row["nct_id"].startswith("NCT") for row in trials)
        assert all(row["first_posted"] is not None for row in trials)
        assert any(row["phases"] for row in trials)
        assert any(row["std_ages"] for row in trials)
        assert any(row["minimum_age"] for row in trials)
        assert any(row["has_results"] for row in trials)
        arms = rows(staged / "arms.parquet")
        assert {"EXPERIMENTAL"} <= {row["arm_type"] for row in arms}
        interventions = rows(staged / "interventions.parquet")
        assert any(row["arm_labels"] for row in interventions)
        mesh = rows(staged / "mesh.parquet")
        assert {"condition", "intervention"} == {row["kind"] for row in mesh}
        analyses = rows(staged / "primary_analyses.parquet")
        assert analyses and any(row["p_value"] is not None for row in analyses)

    def test_interventional_filter(self, real_settings, tmp_path):
        records = list(iter_studies(SAMPLE))
        observational = json.loads(json.dumps(records[0]))
        observational["protocolSection"]["identificationModule"]["nctId"] = "NCT99999998"
        observational["protocolSection"]["designModule"]["studyType"] = "OBSERVATIONAL"
        path = tmp_path / "mixed.jsonl"
        path.write_text(json.dumps(records[0]) + "\n" + json.dumps(observational) + "\n", encoding="utf8")
        counts = ingest_ctgov(real_settings, path)
        assert counts["trials"] == (
            1 if records[0]["protocolSection"]["designModule"]["studyType"] == "INTERVENTIONAL" else 0
        )

    def test_duplicates_are_written_once(self, real_settings, tmp_path):
        record = next(iter_studies(SAMPLE))
        path = tmp_path / "dup.jsonl"
        path.write_text((json.dumps(record) + "\n") * 2, encoding="utf8")
        assert ingest_ctgov(real_settings, path, interventional_only=False)["trials"] == 1

    def test_bulk_zip_layout(self, real_settings, tmp_path):
        import zipfile

        records = list(iter_studies(SAMPLE))[:2]
        path = tmp_path / "bulk.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for i, record in enumerate(records):
                archive.writestr(
                    f"{i:02d}/{record['protocolSection']['identificationModule']['nctId']}.json", json.dumps(record)
                )
            archive.writestr("readme.txt", "not a study")
        assert sum(1 for _ in iter_studies(path)) == 2

    def test_missing_input_says_what_to_do(self, real_settings):
        with pytest.raises(FileNotFoundError, match="gr snapshot ctgov"):
            ingest_ctgov(real_settings)


class TestSourceParsers:
    def test_chembl_extraction_from_sqlite(self, real_settings):
        raw = real_settings.paths.raw("chembl", "37")
        raw.mkdir(parents=True)
        database = raw / "work" / "chembl_37.db"
        database.parent.mkdir()
        con = sqlite3.connect(database)
        con.executescript(
            """
            CREATE TABLE molecule_dictionary(molregno INTEGER, chembl_id TEXT);
            CREATE TABLE molecule_hierarchy(molregno INTEGER, parent_molregno INTEGER);
            CREATE TABLE activities(activity_id INTEGER, assay_id INTEGER, molregno INTEGER, pchembl_value REAL, potential_duplicate INTEGER, data_validity_comment TEXT);
            CREATE TABLE assays(assay_id INTEGER, tid INTEGER, confidence_score INTEGER);
            CREATE TABLE target_dictionary(tid INTEGER, target_type TEXT, organism TEXT);
            CREATE TABLE target_components(tid INTEGER, component_id INTEGER);
            CREATE TABLE component_sequences(component_id INTEGER, accession TEXT);
            CREATE TABLE molecule_atc_classification(mol_atc_id INTEGER, level5 TEXT, molregno INTEGER);
            CREATE TABLE atc_classification(level5 TEXT, level2 TEXT);
            INSERT INTO molecule_dictionary VALUES (1,'CHEMBL_PARENT'),(2,'CHEMBL_SALT'),(3,'CHEMBL_WEAK');
            INSERT INTO molecule_hierarchy VALUES (1,1),(2,1),(3,3);
            INSERT INTO assays VALUES (10,100,9),(11,101,9),(12,100,3);
            INSERT INTO target_dictionary VALUES (100,'SINGLE PROTEIN','Homo sapiens'),(101,'SINGLE PROTEIN','Mus musculus');
            INSERT INTO target_components VALUES (100,1000),(101,1001);
            INSERT INTO component_sequences VALUES (1000,'P11111'),(1001,'P22222');
            INSERT INTO activities VALUES
              (1,10,2,7.5,0,NULL), (2,10,1,6.8,0,NULL), (3,10,3,5.0,0,NULL),
              (4,11,1,9.0,0,NULL), (5,12,1,9.0,0,NULL), (6,10,1,9.5,1,NULL), (7,10,1,9.5,0,'Outside typical range');
            INSERT INTO molecule_atc_classification VALUES (1,'L01XX01',1);
            INSERT INTO atc_classification VALUES ('L01XX01','L01');
            """
        )
        con.commit()
        con.close()
        assert others.stage_chembl(real_settings) == 1
        staged = real_settings.paths.staged("chembl", "37")
        row = rows(staged / "potent_activity.parquet")[0]
        # Salt activity rolls up to the parent. Mouse, low-confidence, duplicate and flagged rows are excluded.
        assert row["parent_chembl_id"] == "CHEMBL_PARENT" and row["accession"] == "P11111"
        assert row["max_pchembl"] == 7.5 and row["n_activities"] == 2
        assert rows(staged / "atc_classes.parquet")[0]["level2"] == "L01"
        # A database that was already present is not deleted.
        assert database.exists()

    def test_chembl_archive_is_cleaned_up(self, real_settings):
        raw = real_settings.paths.raw("chembl", "37")
        raw.mkdir(parents=True)
        work = real_settings.paths.root / "chembl_37.db"
        con = sqlite3.connect(work)
        con.executescript(
            """
            CREATE TABLE molecule_dictionary(molregno INTEGER, chembl_id TEXT);
            CREATE TABLE molecule_hierarchy(molregno INTEGER, parent_molregno INTEGER);
            CREATE TABLE activities(assay_id INTEGER, molregno INTEGER, pchembl_value REAL, potential_duplicate INTEGER, data_validity_comment TEXT);
            CREATE TABLE assays(assay_id INTEGER, tid INTEGER, confidence_score INTEGER);
            CREATE TABLE target_dictionary(tid INTEGER, target_type TEXT, organism TEXT);
            CREATE TABLE target_components(tid INTEGER, component_id INTEGER);
            CREATE TABLE component_sequences(component_id INTEGER, accession TEXT);
            CREATE TABLE molecule_atc_classification(level5 TEXT, molregno INTEGER);
            CREATE TABLE atc_classification(level5 TEXT, level2 TEXT);
            """
        )
        con.close()
        with tarfile.open(raw / "chembl_37_sqlite.tar.gz", "w:gz") as tar:
            tar.add(work, arcname="chembl_37/chembl_37_sqlite/chembl_37.db")
        assert others.stage_chembl(real_settings) == 0
        assert not list(raw.rglob("*.db"))

    def test_sysndd_pagination(self, real_settings, monkeypatch):
        pages = {
            0: {"meta": [{"nextItemID": 2}], "data": [{"entity_id": 1, "symbol": "A"}]},
            1: {"meta": [{"nextItemID": 3}], "data": [{"entity_id": 2, "symbol": "B"}]},
            2: {"meta": [{"nextItemID": "null"}], "data": [{"entity_id": 3, "symbol": "C"}]},
        }

        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def fake(request, timeout=0):
            after = int(request.full_url.split("page_after=")[1])
            return Response(json.dumps(pages[after]).encode())

        monkeypatch.setattr(others.urllib.request, "urlopen", fake)
        assert others.fetch_sysndd(real_settings) == 3
        saved = real_settings.paths.raw("sysndd", real_settings.current_version("sysndd")) / "entities.json"
        assert [row["symbol"] for row in json.loads(saved.read_text(encoding="utf8"))] == ["A", "B", "C"]

    def test_openfda_labels_are_cached_and_handle_no_match(self, real_settings, monkeypatch):
        import urllib.error

        calls = []

        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def fake(request, timeout=0):
            calls.append(request.full_url)
            if "UNKNOWN" in request.full_url:
                raise urllib.error.HTTPError(request.full_url, 404, "none", None, None)
            return Response(
                json.dumps(
                    {"results": [{"pediatric_use": ["Safe from age 5."], "boxed_warning": ["Warning."]}]}
                ).encode()
            )

        monkeypatch.setattr(others.urllib.request, "urlopen", fake)
        assert others.fetch_openfda_labels(real_settings, ["RISPERIDONE", "UNKNOWN"], sleep=0) == 2
        assert len(calls) == 2
        others.fetch_openfda_labels(real_settings, ["RISPERIDONE", "UNKNOWN"], sleep=0)
        assert len(calls) == 2
        labels = {r["drug_name"]: r for r in rows(real_settings.paths.staged("openfda", "live") / "labels.parquet")}
        assert labels["RISPERIDONE"]["has_boxed_warning"] and labels["RISPERIDONE"]["has_pediatric_section"]
        assert labels["UNKNOWN"]["found"] is False

    def test_cto_labels(self, real_settings, tmp_path):
        path = tmp_path / "cto.csv"
        path.write_text("nct_id,label\nnct00000001,1\nNCT00000002,0\nNCT00000003,maybe\n", encoding="utf8")
        assert others.stage_cto(real_settings, path) == 2

    def test_drugcentral_keeps_human_targets_and_splits_genes(self, settings):
        staged = rows(settings.paths.staged("drugcentral", "2027") / "targets.parquet")
        assert {row["gene_symbol"] for row in staged} == {"ONCOGENE", "SLC6A4", "DRD2"}
        assert any(row["is_moa"] for row in staged)

    def test_gencc_unknown_gene_is_dropped_later(self, settings):
        staged = rows(settings.paths.staged("gencc", "2026-11-04") / "submissions.parquet")
        assert len(staged) == 3
        curated = rows(settings.paths.biology / "gene_disease_curated.parquet")
        # "Limited" has no score and an unknown gene has no ID, so only the Definitive CHD8 row survives from GenCC.
        assert [row for row in curated if row["source"] == "gencc"] and all(
            row["score"] == 1.0 for row in curated if row["source"] == "gencc"
        )

    def test_sysndd_maps_omim_and_falls_back_to_the_ndd_branch(self, settings):
        curated = [
            row for row in rows(settings.paths.biology / "gene_disease_curated.parquet") if row["source"] == "sysndd"
        ]
        diseases = {row["disease_id"] for row in curated}
        assert "MONDO_0010383" in diseases  # OMIM 300624 maps to Fragile X
        assert "MONDO_0700092" in diseases  # an unmapped NDD entity goes to the generic branch
        assert len(curated) == 2  # the non-NDD entity is dropped


class TestSssom:
    def test_round_trip_and_comments(self, tmp_path):
        path = tmp_path / "mappings.tsv"
        write_sssom(
            path,
            [
                {
                    "subject_label": "x",
                    "predicate_id": "skos:exactMatch",
                    "object_id": "CHEMBL1",
                    "mapping_justification": "m",
                    "author_label": "a",
                    "comment": "c",
                }
            ],
            "a comment",
        )
        assert path.read_text(encoding="utf8").startswith("# a comment")
        assert read_sssom(path)["x"][0].object_id == "CHEMBL1"

    def test_shipped_files_parse(self):
        mappings = read_sssom(repo_root() / "curation" / "drug_mappings.sssom.tsv")
        assert mappings["zx008"][0].object_id == "CHEMBL87493"
        assert read_sssom(repo_root() / "curation" / "condition_mappings.sssom.tsv") == {}

    def test_missing_file_is_empty(self, tmp_path):
        assert read_sssom(tmp_path / "none.tsv") == {}


def dictionary() -> DrugDictionary:
    d = DrugDictionary()
    d.add(
        DrugRecord("CHEMBL1", "ASPIRIN", "CHEMBL1", "ENTITY1", "Small molecule"),
        ["ASPIRIN", "acetylsalicylic acid", "GTX-102"],
    )
    d.add(DrugRecord("CHEMBL2", "ASPIRIN SODIUM", "CHEMBL1", "ENTITY1", "Small molecule"), ["ASPIRIN SODIUM"])
    d.add(DrugRecord("CHEMBL3", "IBUPROFEN", "CHEMBL3", "ENTITY3", "Small molecule"), ["IBUPROFEN", "brandx"])
    d.add(DrugRecord("CHEMBL4", "NAPROXEN", "CHEMBL4", "ENTITY4", "Small molecule"), ["NAPROXEN", "brandx"])
    return d


class TestResolverCascade:
    def resolve(self, mention, **kwargs):
        curated = kwargs.pop("curated", {})
        external = kwargs.pop("external", None)
        return DrugResolver(dictionary(), curated, external).resolve(mention, **kwargs)

    def test_tiers_in_order(self):
        assert self.resolve("Aspirin")[1][0].tier == "exact"
        assert self.resolve("Aspirin 100 mg oral tablets")[1][0].tier == "cleaned"
        assert {link.pharm_entity for link in self.resolve("aspirin + ibuprofen")[1]} == {"ENTITY1", "ENTITY3"}
        assert self.resolve("mystery", other_names=["Ibuprofen"])[1][0].tier == "other_names"
        assert self.resolve("GTX102 drops daily")[1][0].tier in ("cleaned", "code")
        assert self.resolve("mystery", registry_mapped=["CHEMBL3"])[1][0].tier == "open_targets"
        assert self.resolve("mystery", mesh_terms=["Ibuprofen"])[1][0].tier == "registry_mesh"

    def test_salt_and_parent_are_the_same_entity(self):
        assert self.resolve("aspirin sodium")[1][0].pharm_entity == "ENTITY1"

    def test_two_mesh_drugs_are_not_a_single_answer(self):
        assert self.resolve("mystery", mesh_terms=["Ibuprofen", "Naproxen"])[0] == "unresolved"

    def test_ambiguous_key_never_links(self):
        status, links = self.resolve("brandx")
        assert status == "ambiguous" and links == []
        assert "brandx" in dictionary().ambiguous_keys

    def test_placebo_and_non_drug(self):
        assert self.resolve("Placebo tablets")[0] == "placebo"
        assert self.resolve("Genetic testing")[0] == "non_drug"
        assert self.resolve("")[0] == "placebo"

    def test_manual_mapping_beats_everything(self):
        curated = {"aspirin": [Mapping("aspirin", "CHEMBL3", "m", "a", "")]}
        status, links = self.resolve("Aspirin", curated=curated)
        assert status == "resolved" and links[0].pharm_entity == "ENTITY3" and links[0].tier == "manual"

    def test_manual_can_mark_a_non_drug(self):
        curated = {"aspirin": [Mapping("aspirin", "gr:non_drug", "m", "a", "")]}
        assert self.resolve("Aspirin", curated=curated) == ("non_drug", [])

    def test_manual_applies_to_a_code_inside_a_longer_string(self):
        curated = {"zx008": [Mapping("zx008", "CHEMBL3", "m", "a", "")]}
        assert self.resolve("ZX008 0.2 mg/kg/day", curated=curated)[1][0].tier == "manual"

    def test_external_answers_come_last(self):
        external = {"pubchem": {"mystery": ["CHEMBL3"]}, "llm": {"mystery2": ["CHEMBL4"]}}
        assert self.resolve("mystery", external=external)[1][0].tier == "pubchem"
        assert self.resolve("mystery2", external=external)[1][0].tier == "llm"


class TestPubchem:
    def test_unique_synonym_links(self, settings):
        from repositioner.resolve.pubchem import pubchem_links

        links = pubchem_links(settings, ["ABC123 tablets"], fetch=lambda name: ["Risperidone", "abc123"], sleep=0)
        assert links == {"ABC123 tablets": ["CHEMBL85"]}

    def test_several_drugs_are_not_a_safe_link(self, settings):
        from repositioner.resolve.pubchem import pubchem_links

        fetch = lambda name: ["Risperidone", "Aripiprazole"]  # noqa: E731
        assert pubchem_links(settings, ["DEF456"], fetch=fetch, sleep=0) == {}

    def test_answers_are_cached(self, settings):
        from repositioner.resolve.pubchem import pubchem_links

        calls = []

        def fetch(name):
            calls.append(name)
            return []

        pubchem_links(settings, ["GHI789"], fetch=fetch, sleep=0)
        pubchem_links(settings, ["GHI789"], fetch=fetch, sleep=0)
        assert calls == ["ghi789"]


class FakeBatches:
    def __init__(self, reply):
        self.reply = reply
        self.created = None

    def create(self, requests):
        self.created = requests
        return SimpleNamespace(id="batch-1", processing_status="in_progress")

    def retrieve(self, batch_id):
        return SimpleNamespace(id=batch_id, processing_status="ended")

    def results(self, batch_id):
        return [self.reply(request) for request in self.created]


def succeeded(request, ids, stop_reason="end_turn"):
    text = json.dumps({"chembl_ids": ids, "is_drug": True})
    message = SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)])
    return SimpleNamespace(custom_id=request["custom_id"], result=SimpleNamespace(type="succeeded", message=message))


class TestLlmAdjudication:
    def run(self, settings, mention, reply):
        from repositioner.resolve.llm import adjudicate

        batches = FakeBatches(reply)
        client = SimpleNamespace(messages=SimpleNamespace(batches=batches))
        return adjudicate(settings, [mention], client=client, poll_seconds=0), batches

    def test_request_shape(self, settings):
        answers, batches = self.run(
            settings, "Risperidone-like experimental form A", lambda r: succeeded(r, ["CHEMBL85"])
        )
        params = batches.created[0]["params"]
        assert params["model"] == "claude-opus-5-5"
        assert params["output_config"]["format"]["type"] == "json_schema"
        assert "temperature" not in params and "fallbacks" not in params
        assert answers == {"Risperidone-like experimental form A": ["CHEMBL85"]}

    def test_invented_ids_are_dropped(self, settings):
        answers, _ = self.run(settings, "Risperidone-like form B", lambda r: succeeded(r, ["CHEMBL_INVENTED"]))
        assert answers == {"Risperidone-like form B": []}

    def test_refusal_stays_unresolved(self, settings):
        answers, _ = self.run(settings, "Risperidone-like form C", lambda r: succeeded(r, ["CHEMBL85"], "refusal"))
        assert answers == {"Risperidone-like form C": []}

    def test_errored_item_stays_unresolved(self, settings):
        def reply(request):
            return SimpleNamespace(custom_id=request["custom_id"], result=SimpleNamespace(type="errored"))

        answers, _ = self.run(settings, "Risperidone-like form D", reply)
        assert answers == {"Risperidone-like form D": []}

    def test_answers_are_cached_across_runs(self, settings):
        first, _ = self.run(settings, "Risperidone-like form E", lambda r: succeeded(r, ["CHEMBL85"]))
        second, batches = self.run(
            settings, "Risperidone-like form E", lambda r: pytest.fail("should not call the API")
        )
        assert first == second and batches.created is None

    def test_no_candidates_means_no_call(self, settings):
        answers, batches = self.run(settings, "qqqqqq", lambda r: pytest.fail("should not call the API"))
        assert answers == {"qqqqqq": []} and batches.created is None

    def test_external_links_persist(self, settings):
        from repositioner.resolve.drugs import load_external_links, save_external_links

        path = settings.paths.resolved / "external_links.json"
        original = path.read_text(encoding="utf8") if path.exists() else None
        try:
            save_external_links(settings, "llm", {"Some Mention": ["CHEMBL85"], "No Link": []})
            assert load_external_links(settings)["llm"] == {"some mention": ["CHEMBL85"]}
        finally:
            if original is None:
                path.unlink(missing_ok=True)
            else:
                path.write_text(original, encoding="utf8")


def write_gz(path: Path, text: str) -> None:
    with gzip.open(path, "wt", encoding="utf8") as handle:
        handle.write(text)


def test_a_part_outside_the_release_listing_stops_the_snapshot(real_settings, monkeypatch):
    """Stages read whole directories, so a leftover part with another name would double a table."""
    from repositioner.ingest import snapshot

    version = real_settings.sources.sources["opentargets"].current
    directory = real_settings.paths.raw("opentargets", version) / "disease"
    directory.mkdir(parents=True)
    (directory / "data.parquet").write_bytes(b"PAR1xxxxPAR1")
    monkeypatch.setattr(snapshot, "list_parquet", lambda url: ["00000000.parquet"])
    with pytest.raises(snapshot.SnapshotError, match="not in the release listing"):
        snapshot.snapshot_source(real_settings, "opentargets", version, datasets=["disease"])


def test_a_label_server_error_is_recorded_as_unknown_and_not_cached(real_settings, monkeypatch):
    import io
    import json as json_module
    import urllib.error

    from repositioner.dbutil import connect, read_parquet
    from repositioner.ingest import others

    def fake(request, timeout=60):
        url = request.full_url
        if "BROKEN" in url:
            raise urllib.error.HTTPError(url, 500, "server error", {}, None)
        if "MISSING" in url:
            raise urllib.error.HTTPError(url, 404, "not found", {}, None)
        body = io.BytesIO(json_module.dumps({"results": [{"pediatric_use": ["Safe in children."]}]}).encode())
        body.__enter__ = lambda self=body: body
        body.__exit__ = lambda *args: False
        return body

    monkeypatch.setattr(others.urllib.request, "urlopen", fake)
    assert others.fetch_openfda_labels(real_settings, ["BROKEN", "GOOD", "MISSING"], sleep=0) == 3
    out = real_settings.paths.staged("openfda", "live")
    rows = dict(connect().execute(f"SELECT drug_name, found FROM {read_parquet(out / 'labels.parquet')}").fetchall())
    assert rows == {"BROKEN": None, "GOOD": True, "MISSING": False}
    assert json_module.loads((out / "failed_lookups.json").read_text(encoding="utf8")) == ["BROKEN"]
    cache = real_settings.paths.cache / "openfda"
    assert not (cache / "broken.json").exists() and (cache / "missing.json").exists()
