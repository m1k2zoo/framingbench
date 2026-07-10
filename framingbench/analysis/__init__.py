"""Analysis modules for the FramingBench paper studies.

Each module holds the logic for one study (the ablations and mitigations) and
exposes an `analyze(...)` function that returns a results dict. Some also expose
a run-side function (sanitize, judge, guardrails, generate_criteria). The
scripts/analyze.py and scripts/run_study.py dispatchers call into these.
"""
