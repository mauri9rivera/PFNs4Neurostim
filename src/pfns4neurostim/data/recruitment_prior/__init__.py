"""Synthetic one-dimensional recruitment-curve prior for finetuning TabPFN-2.5 (Hypothesis D, exploratory arm).

Declared config: ``configs/generator/recruitment_prior_mvp.yaml``. Spec and navigation:
``.research_assistant/docs/ideas/recruitment-curve-finetuning/`` (start at ``plan.md``).

Modules (plan Step 2): ``families`` (curve shapes), ``axes`` (shape-side axis samplers), ``noise`` (Gamma noise plus
additive floor, solved for a signal-to-noise target) and ``placement`` (context size, context placement, query
intensities). The generator that composes them (``generator``, ``shards``) is plan Step 3.
"""
