"""Choose graph-free temporal baselines under an explicit parameter budget."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Protocol


class HasParameters(Protocol):
    def parameters(self): ...


def count_parameters(model: HasParameters) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


@dataclass(frozen=True)
class ParameterMatch:
    reference_parameters: int
    baseline_parameters: int
    selected_hidden_dim: int
    relative_gap: float


def choose_parameter_matched_hidden_dim(
    reference_model: HasParameters,
    temporal_factory: Callable[[int], HasParameters],
    hidden_dim_candidates: Iterable[int],
) -> ParameterMatch:
    """Select the temporal capacity closest to the graph-model parameter count."""
    reference = count_parameters(reference_model)
    candidates = []
    for hidden_dim in sorted(set(int(value) for value in hidden_dim_candidates if value > 0)):
        baseline = count_parameters(temporal_factory(hidden_dim))
        candidates.append((abs(baseline - reference), hidden_dim, baseline))
    if not candidates:
        raise ValueError("at least one positive hidden dimension is required")
    _, hidden_dim, baseline = min(candidates)
    return ParameterMatch(
        reference_parameters=reference,
        baseline_parameters=baseline,
        selected_hidden_dim=hidden_dim,
        relative_gap=abs(baseline - reference) / max(reference, 1),
    )
