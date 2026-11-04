"""A read-only API over a release. Every response carries the disclaimer and data date."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import duckdb
from fastapi import FastAPI, HTTPException, Query

from repositioner.serve import DISCLAIMER

SORTS = {
    "priority": "tier_rank ASC, attention_percentile ASC, drug_id ASC",
    "attention": "attention_percentile DESC, drug_id ASC",
    "direct": "direct_score DESC, drug_id ASC",
}


def create_app(release_path: Path | str | None = None) -> FastAPI:
    path = Path(release_path or os.environ.get("GR_RELEASE", ""))
    if not path.is_file():
        raise FileNotFoundError(f"release not found: {path}. Set GR_RELEASE or run: gr release build")
    app = FastAPI(
        title="Clinical-Trials Graph Repositioner",
        description=f"{DISCLAIMER} Research use only. No patient data.",
        version="1",
    )

    def query(sql: str, params: list[Any] | None = None) -> list[dict]:
        con = duckdb.connect(str(path), read_only=True)
        try:
            cursor = con.execute(sql, params or [])
            columns = [column[0] for column in cursor.description]
            return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]
        finally:
            con.close()

    def meta() -> dict:
        return json.loads(query("SELECT value FROM meta")[0]["value"])

    def wrap(payload: dict) -> dict:
        info = meta()
        return {
            **payload,
            "release": info["release"],
            "ctgov_processed": info["ctgov_processed"],
            "disclaimer": DISCLAIMER,
        }

    def group_of(identifier: str) -> str:
        rows = query('SELECT DISTINCT "group" FROM groups WHERE "group" = ?', [identifier])
        if rows:
            return rows[0]["group"]
        rows = query('SELECT DISTINCT "group" FROM groups WHERE disease_id = ?', [identifier])
        if not rows:
            raise HTTPException(404, f"unknown disease or group: {identifier}")
        if len(rows) > 1:
            names = sorted(row["group"] for row in rows)
            raise HTTPException(409, f"{identifier} belongs to several groups, so choose one: {names}")
        return rows[0]["group"]

    def drug_of(identifier: str) -> str:
        rows = query("SELECT DISTINCT drug_id FROM drug_ids WHERE chembl_id = ?", [identifier])
        if rows:
            return rows[0]["drug_id"]
        rows = query(
            "SELECT DISTINCT drug_id FROM candidates WHERE drug_id = ? OR lower(drug_name) = lower(?)",
            [identifier, identifier],
        )
        if not rows:
            raise HTTPException(404, f"unknown drug: {identifier}")
        return rows[0]["drug_id"]

    @app.get("/v1/meta")
    def get_meta() -> dict:
        """Release version, data dates, attributions and licences."""
        return meta()

    @app.get("/v1/diseases/{disease_id}/candidates")
    def candidates(
        disease_id: str,
        tier: list[str] = Query(default=[]),
        domain: str | None = None,
        attention_max: float | None = None,
        paediatric_only: bool = False,
        untested_only: bool = False,
        include_caution: bool = False,
        sort: str = "priority",
        limit: int = Query(default=50, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> dict:
        """For this NDD, which drugs? Highest support with lowest attention comes first."""
        group = group_of(disease_id)
        if sort not in SORTS:
            raise HTTPException(422, f"sort must be one of {sorted(SORTS)}")
        where, params = ['"group" = ?'], [group]
        if tier:
            where.append(f"support_tier IN ({','.join('?' for _ in tier)})")
            params.extend(tier)
        elif not include_caution:
            where.append("support_tier <> 'caution'")
        if domain:
            where.append("list_contains(symptom_domains, ?)")
            params.append(domain)
        if attention_max is not None:
            where.append("attention_percentile <= ?")
            params.append(attention_max)
        if paediatric_only:
            where.append("paediatric_trials > 0")
        if untested_only:
            where.append("NOT tested_in_group")
        rows = query(
            f"SELECT * FROM candidates WHERE {' AND '.join(where)} ORDER BY {SORTS[sort]} LIMIT ? OFFSET ?",
            [*params, limit, offset],
        )
        total = query(f"SELECT count(*) AS n FROM candidates WHERE {' AND '.join(where)}", params)[0]["n"]
        return wrap({"group": group, "total": total, "candidates": rows})

    @app.get("/v1/diseases/{disease_id}/cautions")
    def cautions(disease_id: str, limit: int = Query(default=100, ge=1, le=1000)) -> dict:
        """Drugs whose direct evidence points the wrong way for this disease."""
        group = group_of(disease_id)
        rows = query(
            """SELECT * FROM candidates WHERE "group" = ? AND support_tier = 'caution'
               ORDER BY direct_score DESC, drug_id LIMIT ?""",
            [group, limit],
        )
        return wrap({"group": group, "cautions": rows})

    @app.get("/v1/drugs/{drug_id}/indications")
    def indications(drug_id: str, limit: int = Query(default=50, ge=1, le=200)) -> dict:
        """For this drug, which NDDs and symptom domains?"""
        drug = drug_of(drug_id)
        rows = query(
            """SELECT * FROM candidates WHERE drug_id = ?
               ORDER BY tier_rank ASC, attention_percentile ASC, "group" ASC LIMIT ?""",
            [drug, limit],
        )
        return wrap({"drug_id": drug, "indications": rows})

    @app.get("/v1/pairs/{drug_id}/{disease_id}")
    def pair(drug_id: str, disease_id: str) -> dict:
        """Why this pair? Returns the full evidence card, or the summary row if no card was pre-built."""
        drug, group = drug_of(drug_id), group_of(disease_id)
        cards = query('SELECT card FROM cards WHERE "group" = ? AND drug_id = ?', [group, drug])
        if cards:
            return wrap({"card": json.loads(cards[0]["card"])})
        rows = query('SELECT * FROM candidates WHERE "group" = ? AND drug_id = ?', [group, drug])
        if not rows:
            raise HTTPException(404, f"no record for {drug} in {group}")
        return wrap({"summary": rows[0], "card": None})

    @app.get("/v1/trials/related")
    def related(
        drug_id: str,
        disease_id: str,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict:
        """Which trials bear on this pair, including failures?"""
        drug, group = drug_of(drug_id), group_of(disease_id)
        rows = query(
            """SELECT * FROM related_trials WHERE "group" = ? AND drug_id = ?
               ORDER BY in_group DESC, stage_rank DESC, first_posted DESC LIMIT ?""",
            [group, drug, limit],
        )
        return wrap({"group": group, "drug_id": drug, "trials": rows})

    return app


def app_from_environment() -> FastAPI:
    return create_app()
