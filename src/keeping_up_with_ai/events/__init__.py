"""Incremental semantic event clustering and contextual entity matching."""

from keeping_up_with_ai.events.clustering import ALGORITHM_VERSION, IncrementalEventClusterer
from keeping_up_with_ai.events.lifecycle import (
    EVENT_ACTIVE,
    EVENT_ARCHIVED,
    EVENT_INACTIVE,
    EVENT_PROVISIONAL,
    refresh_event_lifecycles,
)
from keeping_up_with_ai.events.matching import (
    evaluate_contextual_compatibility,
    extract_event_signals,
)

__all__ = [
    "ALGORITHM_VERSION",
    "EVENT_ACTIVE",
    "EVENT_ARCHIVED",
    "EVENT_INACTIVE",
    "EVENT_PROVISIONAL",
    "IncrementalEventClusterer",
    "evaluate_contextual_compatibility",
    "extract_event_signals",
    "refresh_event_lifecycles",
]
