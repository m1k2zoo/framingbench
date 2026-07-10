"""Templated variant generation for FramingBench.

Three-tier system:
  Tier 1 (mechanical): P1, P3, M2 — script-only, no agent needed
  Tier 2 (templated): Q2-Q5, M6, M8, R1, R3, P2 — agent extracts, template inserts
  Tier 3 (constrained): M1, M3, M4, M5, M7, Q1, R2 — agent-generated with rules
"""
