"""Analysis utilities for the multi-objective natural policy gradient study.

This package turns per-seed training logs (see ``analysis.results`` for the
schema) into the three "main results" artifacts:

1. per-objective learning curves (mean +/- 95% CI over seeds),
2. the path through objective space (2-objective tasks) vs. a reference
   Pareto front, and
3. final scalar criteria (sum, min, sum-log of normalized returns).

It is deliberately independent of how the methods themselves are trained:
anything that writes the results schema can be plotted/scored here.
"""
