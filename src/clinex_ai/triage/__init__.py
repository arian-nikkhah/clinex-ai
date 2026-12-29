"""Two-part 4-level emergency triage engine (Objective LLM Signals + Deterministic Rules)."""

from clinex_ai.triage.rules_engine import (
    FutureSemanticTriageHook,
    NoOpSemanticTriageHook,
    evaluate_triage_level,
)
from clinex_ai.triage.signal_extractor import (
    extract_deterministic_signals,
    extract_signals_with_llm,
)

__all__ = [
    "extract_deterministic_signals",
    "extract_signals_with_llm",
    "evaluate_triage_level",
    "FutureSemanticTriageHook",
    "NoOpSemanticTriageHook",
]
