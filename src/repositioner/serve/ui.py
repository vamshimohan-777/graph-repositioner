"""A thin Streamlit view over a release. Run with: gr ui --release path/to/release.duckdb"""

from __future__ import annotations

import json
import os
import sys

import duckdb
import streamlit as st

from repositioner.serve import DISCLAIMER


def main() -> None:
    path = os.environ.get("GR_RELEASE") or (sys.argv[1] if len(sys.argv) > 1 else "")
    st.set_page_config(page_title="Graph Repositioner", layout="wide")
    st.title("Clinical-Trials Graph Repositioner")
    st.warning(f"{DISCLAIMER} Research use only. No patient data.")
    if not path or not os.path.exists(path):
        st.error("No release found. Set GR_RELEASE, or run: gr ui --release path/to/release.duckdb")
        return
    con = duckdb.connect(path, read_only=True)
    meta = json.loads(con.execute("SELECT value FROM meta").fetchone()[0])
    st.caption(
        f"Release {meta['release']}. ClinicalTrials.gov data processed {meta['ctgov_processed']}. "
        f"Evidence as of {meta['as_of']}. Data modified as described on the About tab."
    )
    groups = con.execute('SELECT DISTINCT "group", label FROM groups ORDER BY label').fetchall()
    labels = {label: group for group, label in groups}
    options = sorted(labels)
    # Opening on the first name alphabetically shows a group with no candidates, so start on the most studied one.
    start = next((i for i, name in enumerate(options) if labels[name] == "ASD"), 0)
    chosen = st.sidebar.selectbox("Disorder", options, index=start)
    group = labels[chosen]
    tiers = st.sidebar.multiselect(
        "Support tier", ["S-A", "S-B", "S-C", "low", "not_assessable"], default=["S-A", "S-B", "S-C"]
    )
    attention_max = st.sidebar.slider("Highest attention percentile", 0.0, 1.0, 1.0, 0.05)
    untested = st.sidebar.checkbox("Untested in this disorder only", value=False)
    paediatric = st.sidebar.checkbox("Paediatric trial exposure only", value=False)

    where = ['"group" = ?', "attention_percentile <= ?"]
    params: list = [group, attention_max]
    if tiers:
        where.append(f"support_tier IN ({','.join('?' for _ in tiers)})")
        params.extend(tiers)
    if untested:
        where.append("NOT tested_in_group")
    if paediatric:
        where.append("paediatric_trials > 0")
    frame = con.execute(
        f"""SELECT drug_name, drug_id, support_tier, direction, attention_percentile, direct_score, network_percentile,
                   evidence_status, target_symbols, paediatric_trials, serious_warning, cytotoxic_class, oncology_dominant
            FROM candidates WHERE {" AND ".join(where)}
            ORDER BY tier_rank, attention_percentile, drug_id""",
        params,
    ).df()

    candidates_tab, caution_tab, about_tab = st.tabs(["Candidates", "Caution list", "About"])
    with candidates_tab:
        st.subheader(f"{chosen}: {len(frame)} candidates")
        st.caption(
            "Support tier comes from the kind of evidence. Low attention means the field's usual routes are unlikely to reach it."
        )
        if len(frame):
            st.scatter_chart(frame, x="attention_percentile", y="direct_score", color="support_tier")
        st.dataframe(frame, width="stretch", hide_index=True)
        names = frame["drug_name"].tolist()
        if names:
            selected = st.selectbox("Evidence card", names)
            drug = frame.loc[frame["drug_name"] == selected, "drug_id"].iloc[0]
            card = con.execute('SELECT card FROM cards WHERE "group" = ? AND drug_id = ?', [group, drug]).fetchone()
            if card:
                st.json(json.loads(card[0]))
            else:
                st.info(
                    "No card was pre-built for this pair, because it has no direct evidence and no trial in this disorder."
                )
    with caution_tab:
        cautions = con.execute(
            """SELECT drug_name, drug_id, direct_score, target_symbols, evidence_status FROM candidates
               WHERE "group" = ? AND support_tier = 'caution' ORDER BY direct_score DESC, drug_id""",
            [group],
        ).df()
        st.subheader("Direct evidence points the wrong way")
        st.caption("These drugs push a disease gene in the direction opposite to what the disease mechanism suggests.")
        st.dataframe(cautions, width="stretch", hide_index=True)
    with about_tab:
        st.write(meta["modifications"])
        if meta.get("disclosures"):
            st.subheader("Disclosures")
            for item in meta["disclosures"]:
                st.write(f"- {item}")
        st.subheader("Sources and licences")
        st.json(meta["attributions"])
    con.close()


if __name__ == "__main__":
    main()
