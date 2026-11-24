"""Chunked, deterministic filtered link-prediction evaluation."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

import torch


def _known_index(known_triples: Iterable[tuple[int, int, int]]):
    tails: dict[tuple[int, int], set[int]] = defaultdict(set)
    heads: dict[tuple[int, int], set[int]] = defaultdict(set)
    for head, relation, tail in known_triples:
        tails[(int(head), int(relation))].add(int(tail))
        heads[(int(relation), int(tail))].add(int(head))
    return tails, heads


def _rank_queries(
    model: torch.nn.Module,
    query_triples: Sequence[tuple[int, int, int]],
    known: dict[tuple[int, int], set[int]],
    num_entities: int,
    device: torch.device,
    query_batch_size: int,
    entity_chunk_size: int,
    mode: str,
) -> tuple[list[int], list[int]]:
    raw_ranks: list[int] = []
    filtered_ranks: list[int] = []
    all_entities = torch.arange(num_entities, dtype=torch.long, device=device)

    for start in range(0, len(query_triples), query_batch_size):
        batch = query_triples[start:start + query_batch_size]
        heads = torch.tensor([row[0] for row in batch], dtype=torch.long, device=device)
        relations = torch.tensor([row[1] for row in batch], dtype=torch.long, device=device)
        tails = torch.tensor([row[2] for row in batch], dtype=torch.long, device=device)
        true_scores = model(heads, relations, tails).detach().reshape(-1)
        raw_counts = torch.zeros(len(batch), dtype=torch.long, device=device)
        filtered_counts = torch.zeros(len(batch), dtype=torch.long, device=device)

        for entity_start in range(0, num_entities, entity_chunk_size):
            entity_end = min(num_entities, entity_start + entity_chunk_size)
            candidates = all_entities[entity_start:entity_end]
            count = len(candidates)
            if mode == "tail":
                candidate_heads = heads[:, None].expand(-1, count).reshape(-1)
                candidate_relations = relations[:, None].expand(-1, count).reshape(-1)
                candidate_tails = candidates[None, :].expand(len(batch), -1).reshape(-1)
                key_values = [(int(row[0]), int(row[1]), int(row[2])) for row in batch]
                known_sets = [known.get((int(row[0]), int(row[1])), set()) for row in batch]
            else:
                candidate_heads = candidates[None, :].expand(len(batch), -1).reshape(-1)
                candidate_relations = relations[:, None].expand(-1, count).reshape(-1)
                candidate_tails = tails[:, None].expand(-1, count).reshape(-1)
                key_values = [(int(row[0]), int(row[1]), int(row[2])) for row in batch]
                known_sets = [known.get((int(row[1]), int(row[2])), set()) for row in batch]
            scores = model(candidate_heads, candidate_relations, candidate_tails)
            scores = scores.detach().reshape(len(batch), count)
            lower = scores < true_scores[:, None]
            raw_counts += lower.sum(dim=1)

            allowed = torch.ones_like(lower, dtype=torch.bool)
            for row_index, known_values in enumerate(known_sets):
                blocked = [value - entity_start for value in known_values
                           if entity_start <= value < entity_end]
                if blocked:
                    allowed[row_index, torch.tensor(blocked, device=device)] = False
                # The target is never blocked, even if the known-set contains it.
                target = key_values[row_index][2 if mode == "tail" else 0]
                if entity_start <= target < entity_end:
                    allowed[row_index, target - entity_start] = True
            filtered_counts += (lower & allowed).sum(dim=1)

        raw_ranks.extend((raw_counts + 1).cpu().tolist())
        filtered_ranks.extend((filtered_counts + 1).cpu().tolist())
    return raw_ranks, filtered_ranks


def _metrics(raw_ranks: Sequence[int], filtered_ranks: Sequence[int]) -> dict[str, float]:
    if not raw_ranks or not filtered_ranks:
        raise ValueError("evaluation requires at least one query")
    result: dict[str, float] = {
        "raw_mrr": float(sum(1.0 / rank for rank in raw_ranks) / len(raw_ranks)),
        "filtered_mrr": float(sum(1.0 / rank for rank in filtered_ranks) / len(filtered_ranks)),
    }
    for prefix, ranks in (("raw", raw_ranks), ("filtered", filtered_ranks)):
        for k in (1, 5, 10):
            result[f"{prefix}_hits@{k}"] = float(sum(rank <= k for rank in ranks) / len(ranks))
    return result


@torch.no_grad()
def evaluate_filtered(
    model: torch.nn.Module,
    triples: Sequence[tuple[int, int, int]],
    known_triples: Iterable[tuple[int, int, int]],
    num_entities: int,
    *,
    device: str | torch.device = "cuda",
    query_batch_size: int = 32,
    entity_chunk_size: int = 2048,
    return_ranks: bool = False,
) -> dict[str, object]:
    """Evaluate both head and tail prediction with strict-lower-score ranks."""
    if query_batch_size <= 0 or entity_chunk_size <= 0:
        raise ValueError("chunk sizes must be positive")
    device_obj = torch.device(device)
    model.eval()
    model.to(device_obj)
    known_tails, known_heads = _known_index(known_triples)
    raw_tail, filtered_tail = _rank_queries(
        model, triples, known_tails, num_entities, device_obj,
        query_batch_size, entity_chunk_size, "tail",
    )
    raw_head, filtered_head = _rank_queries(
        model, triples, known_heads, num_entities, device_obj,
        query_batch_size, entity_chunk_size, "head",
    )
    raw = raw_tail + raw_head
    filtered = filtered_tail + filtered_head
    result: dict[str, object] = _metrics(raw, filtered)
    if return_ranks:
        result.update({
            "raw_ranks_tail": raw_tail,
            "raw_ranks_head": raw_head,
            "filtered_ranks_tail": filtered_tail,
            "filtered_ranks_head": filtered_head,
        })
    return result
