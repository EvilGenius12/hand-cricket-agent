from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from src.evaluation.metrics import (
    accuracy_step,
    brier_score_step,
    log_loss_step,
    reliability_bins,
)
from src.models.statistical import BasePredictor
from src.simulation.simulator import SimulationResult


@dataclass
class PrequentialResult:
    """Stores per-step and aggregate prequential metrics for one (predictor, opponent, seed) run."""

    predictor_name: str
    opponent_name: str
    seed: int
    step_log_losses: List[float] = field(default_factory=list)
    step_brier_scores: List[float] = field(default_factory=list)
    step_accuracies: List[float] = field(default_factory=list)
    predicted_probs: List[List[float]] = field(default_factory=list)
    true_indices: List[int] = field(default_factory=list)

    @property
    def num_steps(self) -> int:
        return len(self.step_log_losses)

    @property
    def mean_log_loss(self) -> float:
        return sum(self.step_log_losses) / self.num_steps if self.num_steps else 0.0

    @property
    def mean_brier_score(self) -> float:
        return sum(self.step_brier_scores) / self.num_steps if self.num_steps else 0.0

    @property
    def mean_accuracy(self) -> float:
        return sum(self.step_accuracies) / self.num_steps if self.num_steps else 0.0

    def cumulative_mean_log_loss(self) -> List[float]:
        running = 0.0
        out: List[float] = []
        for idx, val in enumerate(self.step_log_losses, start=1):
            running += val
            out.append(running / idx)
        return out

    def calibration_summary(self, num_bins: int = 10) -> Dict[str, List[float]]:
        return reliability_bins(self.predicted_probs, self.true_indices, num_bins=num_bins)


def evaluate_prequential(
    predictor: BasePredictor,
    sim_result: SimulationResult,
) -> PrequentialResult:
    """
    Evaluate `predictor` strictly prequentially on `sim_result`:
    At each step t, predict using history[0:t] BEFORE calling update(move_t).
    """
    predictor.reset()
    index_map = {n: i for i, n in enumerate(predictor.legal)}
    history: List[int] = []

    res = PrequentialResult(
        predictor_name=predictor.name,
        opponent_name=sim_result.opponent_name,
        seed=sim_result.seed,
    )

    for step_rec in sim_result.steps:
        probs = predictor.predict(history=history, context=step_rec.context)
        if len(probs) != predictor.K:
            raise ValueError(f"Expected {predictor.K} probabilities, got {len(probs)}.")
        prob_sum = sum(probs)
        if abs(prob_sum - 1.0) > 1e-5:
            raise ValueError(f"Probabilities from {predictor.name} sum to {prob_sum}, not 1.0.")

        true_idx = index_map[step_rec.opp_move]
        res.step_log_losses.append(log_loss_step(probs, true_idx))
        res.step_brier_scores.append(brier_score_step(probs, true_idx))
        res.step_accuracies.append(accuracy_step(probs, true_idx))
        res.predicted_probs.append(list(probs))
        res.true_indices.append(true_idx)

        predictor.update(
            observed_move=step_rec.opp_move,
            context=step_rec.context,
            my_move=step_rec.my_move,
        )
        history.append(step_rec.opp_move)

    return res


def evaluate_predictors_on_sequence(
    predictors: Sequence[BasePredictor],
    sim_result: SimulationResult,
) -> Dict[str, PrequentialResult]:
    """Run identical-sequence prequential evaluation across multiple predictors."""
    return {p.name: evaluate_prequential(p, sim_result) for p in predictors}