# Test fixtures

`world.py` writes a small synthetic world in the shapes of the real sources. Its outcomes are known in advance, which lets tests assert behaviour and not just that code runs.

`ctgov_real_sample.jsonl.gz` holds real records so the parser is tested against the true shape.

- Source: ClinicalTrials.gov API v2, retrieved 2026-11-04.
- Modifications: contact, location, sponsor, oversight, reference and data-sharing modules were removed, along with adverse event, baseline, participant flow and further-information results sections.
- It is test data, not current registry data. Registry content changes daily.
