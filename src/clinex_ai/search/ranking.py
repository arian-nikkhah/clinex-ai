"""Transparent Bayesian hybrid ranking, calibrated blending, and MMR reranking."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from clinex_ai.schemas.search import ScoreBreakdown


@dataclass(frozen=True, slots=True)
class HybridWeights:
    """Configurable linear weights summing to 1.0 (MVP defaults to pure clinical relevance)."""

    semantic: float = 1.00
    rating: float = 0.00
    availability: float = 0.00

    def __post_init__(self) -> None:
        total = self.semantic + self.rating + self.availability
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"HybridWeights must sum to 1.0, got {total:.6f}.")


def clamp_unit(value: float) -> float:
    """Clamp a floating-point score into `[0.0, 1.0]`."""
    return max(0.0, min(1.0, value))


def compute_bayesian_rating_score(
    rating: float,
    review_count: int,
    *,
    global_mean: float = 4.7,
    prior_weight: int = 10,
    unrated_prior: float = 4.3,
) -> float:
    """Compute a normalized `[0.0, 1.0]` rating quality score using Bayesian smoothing.

    Unrated doctors (`review_count == 0`, `rating == 0.0`) receive a conservative neutral prior
    (`min(global_mean, unrated_prior) / 5.0`) so they are neither crushed to zero nor inflated
    above proven rated specialists.
    """
    if review_count <= 0:
        return clamp_unit(min(global_mean, unrated_prior) / 5.0)
    smoothed = (review_count * rating + prior_weight * global_mean) / (
        review_count + prior_weight
    )
    return clamp_unit(smoothed / 5.0)


URGENT_ONLINE_QUALITY_FLOOR = 0.50


def compute_hybrid_score(
    *,
    semantic_similarity: float,
    rating: float,
    review_count: int,
    is_available: bool,
    weights: HybridWeights,
    global_mean_rating: float = 4.7,
    prior_weight: int = 10,
    unrated_prior: float = 4.3,
    is_online: bool = False,
    online_priority_flipped: bool = False,
    urgent_quality_floor: float = URGENT_ONLINE_QUALITY_FLOOR,
) -> ScoreBreakdown:
    """Combine semantic similarity, Bayesian rating quality, availability, and Level 2/3 flip.

    - In Level 0 & Level 1 (`online_priority_flipped=False`), ranking follows configured clinical
      relevance weights (`9/10` offline specialist beats `7/10` online specialist).
    - In Level 2 & Level 3 (`online_priority_flipped=True`), doctors meeting `urgent_quality_floor`
      receive an immediate online priority flip so a `7/10` online specialist outranks a `9/10`
      offline specialist, while irrelevant online doctors below the floor receive zero boost.
    """
    semantic_score = clamp_unit(semantic_similarity)
    rating_score = compute_bayesian_rating_score(
        rating,
        review_count,
        global_mean=global_mean_rating,
        prior_weight=prior_weight,
        unrated_prior=unrated_prior,
    )
    availability_score = 1.0 if (is_online if online_priority_flipped else is_available) else 0.0

    if online_priority_flipped:
        # Keep a uniform 0.65 relevance scale so below-floor online doctors can NEVER outrank
        # above-floor offline specialists, while qualified online doctors (+0.35) cleanly flip
        # ahead (e.g., online 0.70 -> 0.805 beats offline 0.90 -> 0.585).
        online_bonus = 0.35 if (is_online and semantic_score >= urgent_quality_floor) else 0.0
        hybrid_score = clamp_unit(0.65 * semantic_score + online_bonus)
    else:
        hybrid_score = clamp_unit(
            weights.semantic * semantic_score
            + weights.rating * rating_score
            + weights.availability * availability_score
        )
    return ScoreBreakdown(
        semantic_score=round(semantic_score, 4),
        rating_score=round(rating_score, 4),
        availability_score=availability_score,
        hybrid_score=round(hybrid_score, 4),
    )


def blend_retrieval_scores(
    base_score: float | None,
    expanded_score: float | None,
    *,
    base_weight: float = 0.70,
    expansion_weight: float = 0.30,
    expanded_only_weight: float = 0.60,
) -> float:
    """Calibrated weighted merge of base and expanded retrieval hits (resolves Decision 08).

    - Both base & expanded present: ``base_weight * base + expansion_weight * expanded``.
    - Only base present: preserve ``base`` so strong exact hits are not penalized for falling
      outside the expansion candidate window.
    - Only expanded present: scale by ``expanded_only_weight`` so noisy expansions cannot beat
      strong base matches while genuine multi-hop clinical matches still surface.
    """
    if base_score is not None and expanded_score is not None:
        return clamp_unit(base_weight * base_score + expansion_weight * expanded_score)
    if base_score is not None:
        return clamp_unit(base_score)
    if expanded_score is not None:
        return clamp_unit(expanded_only_weight * expanded_score)
    return 0.0


def _extract_diversity_tokens(doc: Any) -> frozenset[str]:
    """Extract normalized clinical-focus tokens from a doctor's profile card/metadata."""
    tokens: set[str] = set()
    card = getattr(doc, "clinical_card_json", None)
    if isinstance(card, dict):
        clean_card = card.get("clean_card")
        if isinstance(clean_card, dict):
            for key in ("subspecialties", "clinical_focus", "conditions_treated"):
                entries = clean_card.get(key)
                if isinstance(entries, list):
                    for entry in entries:
                        for tok in str(entry).split():
                            if len(tok) >= 3:
                                tokens.add(tok)
    if not tokens:
        meta = getattr(doc, "metadata_json", None)
        if isinstance(meta, dict):
            subs = meta.get("subspecialties")
            if isinstance(subs, list):
                for entry in subs:
                    for tok in str(entry).split():
                        if len(tok) >= 3:
                            tokens.add(tok)
    if not tokens:
        bio = getattr(doc, "bio", None)
        if isinstance(bio, str):
            for tok in bio.split():
                if len(tok) >= 3:
                    tokens.add(tok)
    if not tokens:
        slug = getattr(doc, "specialty_slug", None)
        if isinstance(slug, str) and slug:
            tokens.add(slug)
    return frozenset(tokens)


def _token_jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return (len(a & b) / union) if union else 0.0


def _mmr_select_tier(
    tier: Sequence[tuple[ScoreBreakdown, Any]],
    *,
    limit: int,
    lambda_mult: float,
) -> list[tuple[ScoreBreakdown, Any]]:
    """Apply Maximal Marginal Relevance inside a single priority tier."""
    if len(tier) <= 1 or limit <= 1 or lambda_mult >= 1.0:
        return list(tier[:limit])

    pool_size = min(len(tier), max(limit * 4, 30))
    pool = list(tier[:pool_size])
    tokens_by_idx = [_extract_diversity_tokens(doc) for _, doc in pool]

    selected_indices: list[int] = [0]
    remaining = set(range(1, len(pool)))
    target = min(limit, len(pool))

    while len(selected_indices) < target and remaining:
        best_idx = -1
        best_mmr = -1e9
        for idx in sorted(remaining):
            rel = pool[idx][0].hybrid_score
            max_sim = max(
                _token_jaccard(tokens_by_idx[idx], tokens_by_idx[s_idx])
                for s_idx in selected_indices
            )
            mmr_score = lambda_mult * rel - (1.0 - lambda_mult) * max_sim
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx
        if best_idx < 0:
            break
        selected_indices.append(best_idx)
        remaining.remove(best_idx)

    return [pool[idx] for idx in selected_indices]


def apply_mmr_rerank(
    ranked_candidates: Sequence[tuple[ScoreBreakdown, Any]],
    *,
    limit: int,
    lambda_mult: float = 0.80,
    online_priority_flipped: bool = False,
    urgent_quality_floor: float = URGENT_ONLINE_QUALITY_FLOOR,
) -> list[tuple[ScoreBreakdown, Any]]:
    """Rerank sorted candidates with MMR diversity while preserving Decision 05 tiering.

    When ``online_priority_flipped=True`` (Level 2/3), candidates are partitioned into:
    1. Qualified online specialists (``is_online`` and ``semantic_score >= urgent_quality_floor``)
    2. All remaining specialists
    MMR runs strictly inside each tier so offline or below-floor online doctors can never leapfrog
    qualified online specialists.
    """
    if limit <= 0 or not ranked_candidates:
        return []
    if len(ranked_candidates) <= 1 or limit == 1 or lambda_mult >= 1.0:
        return list(ranked_candidates[:limit])

    clamped_lambda = clamp_unit(lambda_mult)
    if not online_priority_flipped:
        return _mmr_select_tier(
            ranked_candidates,
            limit=limit,
            lambda_mult=clamped_lambda,
        )

    qualified_online: list[tuple[ScoreBreakdown, Any]] = []
    other_candidates: list[tuple[ScoreBreakdown, Any]] = []
    for pair in ranked_candidates:
        scores, doc = pair
        if bool(getattr(doc, "is_online", False)) and scores.semantic_score >= urgent_quality_floor:
            qualified_online.append(pair)
        else:
            other_candidates.append(pair)

    top_tier = _mmr_select_tier(
        qualified_online,
        limit=limit,
        lambda_mult=clamped_lambda,
    )
    if len(top_tier) >= limit:
        return top_tier
    remainder = _mmr_select_tier(
        other_candidates,
        limit=limit - len(top_tier),
        lambda_mult=clamped_lambda,
    )
    return top_tier + remainder
