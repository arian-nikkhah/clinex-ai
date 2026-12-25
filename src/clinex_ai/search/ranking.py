"""Transparent Bayesian hybrid ranking formula (Phase 2, Step 3)."""

from __future__ import annotations

from dataclasses import dataclass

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
