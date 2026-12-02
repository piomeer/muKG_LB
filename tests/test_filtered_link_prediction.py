import math

import torch

from src.py.evaluation.filtered_link_prediction import evaluate_filtered


class IndexScoreModel(torch.nn.Module):
    """Lower entity ids receive lower scores in either query direction."""

    def forward(self, heads, relations, tails):
        return heads.to(torch.float64) + tails.to(torch.float64) * 0.01


def test_filtered_evaluator_preserves_target_and_filters_other_true_entities():
    model = IndexScoreModel()
    # Tail candidate 0 is another known true tail and must be filtered.  The
    # target tail 1 must remain in the ranking.  Head target 0 is rank 1.
    triples = [(0, 0, 1)]
    known = {(0, 0, 0), (0, 0, 1)}

    result = evaluate_filtered(
        model,
        triples,
        known,
        num_entities=4,
        device="cpu",
        query_batch_size=1,
        entity_chunk_size=2,
        return_ranks=True,
    )

    assert result["filtered_ranks_tail"] == [1]
    assert result["filtered_ranks_head"] == [1]
    assert result["filtered_mrr"] == 1.0
    assert result["filtered_hits@1"] == 1.0
    assert result["filtered_hits@5"] == 1.0
    assert result["filtered_hits@10"] == 1.0
    assert result["raw_ranks_tail"] == [2]


def test_filtered_evaluator_is_invariant_to_query_and_entity_chunk_sizes():
    model = IndexScoreModel()
    triples = [(0, 0, 1), (2, 0, 3)]
    known = set(triples)

    one_chunk = evaluate_filtered(
        model, triples, known, 5, device="cpu", query_batch_size=1,
        entity_chunk_size=1, return_ranks=True,
    )
    larger_chunk = evaluate_filtered(
        model, triples, known, 5, device="cpu", query_batch_size=8,
        entity_chunk_size=8, return_ranks=True,
    )

    for key in ("raw_mrr", "filtered_mrr", "filtered_hits@1", "filtered_hits@5"):
        assert math.isclose(one_chunk[key], larger_chunk[key], rel_tol=0, abs_tol=1e-12)
    assert one_chunk["filtered_ranks_tail"] == larger_chunk["filtered_ranks_tail"]
    assert one_chunk["filtered_ranks_head"] == larger_chunk["filtered_ranks_head"]


def test_filtered_evaluator_uses_strict_lower_score_tie_rule():
    class ConstantScore(torch.nn.Module):
        def forward(self, heads, relations, tails):
            return torch.ones_like(heads, dtype=torch.float64)

    result = evaluate_filtered(
        ConstantScore(), [(0, 0, 1)], {(0, 0, 1)}, 3,
        device="cpu", query_batch_size=2, entity_chunk_size=2,
        return_ranks=True,
    )

    assert result["raw_ranks_tail"] == [1]
    assert result["filtered_ranks_tail"] == [1]
    assert result["raw_ranks_head"] == [1]
    assert result["filtered_ranks_head"] == [1]
