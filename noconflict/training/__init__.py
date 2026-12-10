"""Minimal tabular natural-policy-gradient trainer for discrete MO-Gymnasium envs.

The policy-gradient core is shared; the three *methods* differ only in how the
per-objective advantages are combined into a scalar update signal (see
``training.scalarization``). Every run evaluates the current policy every N
environment steps and logs the per-objective return ``J`` in the schema that
``analysis`` consumes.
"""
