"""Finetuning TabPFN-2.5 on the synthetic recruitment-curve prior (finetuning plan Step 5).

``regularisers`` (L2 penalty toward the pretrained weights), ``checkpoint`` (save / load / weights hash -> the
``model_version`` of the finetuned registry row) and ``loop`` (single-pass meta-training over the Step 3 shards).
Plan and decisions: ``.research_assistant/docs/ideas/recruitment-curve-finetuning/`` (start at ``plan.md``).
"""
