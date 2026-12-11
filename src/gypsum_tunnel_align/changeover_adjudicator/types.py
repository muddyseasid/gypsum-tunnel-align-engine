"""Public contracts for mixed-grade changeover evaluation and adjudication.

When a drying tunnel switches between a standard-gypsum board and a
high-density board, both product grades coexist inside the tunnel for the length
of the changeover.  The acceptance criteria of *both* grades must hold at the
same time, and the line has to choose between preparation strategies that trade
waste against changeover latency and board quality:

* ``grade_split_trial`` — isolate the two grades and run a trial per grade.
  Fewer boards are scrapped, but the line has to run down between grades so the
  changeover takes longer.
* ``fast_cut`` — cut the whole recipe in one step.  The changeover is short, but
  the head and tail boards that straddle the cut are baked under the wrong
  thermal profile (over-baked or under-baked).

The adjudicator scores both plans against hard acceptance gates and keeps the
full per-candidate evidence so the decision is auditable after the fact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ChangeoverStrategy(str, Enum):
    """Preparation strategy evaluated during a mixed-grade changeover."""

    GRADE_SPLIT_TRIAL = "grade_split_trial"
    FAST_CUT = "fast_cut"


_STRATEGY_LABELS: dict[ChangeoverStrategy, str] = {
    ChangeoverStrategy.GRADE_SPLIT_TRIAL: "逐型号分型试行（少废板 / 换产期长）",
    ChangeoverStrategy.FAST_CUT: "整道一次性快切（换产快 / 首尾板质风险）",
}


@dataclass(frozen=True, slots=True)
class GradeAcceptanceSpec:
    """Acceptance band that one board grade must satisfy after the changeover."""

    grade_id: str
    target_wetness_pct: float
    wetness_tolerance_pct: float
    max_exhaust_temp_c: float
    min_pass_rate: float = 0.98
    max_overbake_boards: int = 0


@dataclass(frozen=True, slots=True)
class GradeTally:
    """Exact, mergeable integer tally for one grade (order- and shard-invariant)."""

    grade_id: str
    active_count: int
    masked_count: int
    rejected_count: int
    overbake_count: int
    under_dry_count: int
    over_dry_count: int
    forced_fail_count: int
    sum_wet_micro: int
    sum_temp_micro: int
    max_temp_micro: int

    def merge(self, other: GradeTally) -> GradeTally:
        """Commutative associative merge of two independent shard tallies."""
        if self.grade_id != other.grade_id:
            raise ValueError(f"Grade tally mismatch: {self.grade_id} vs {other.grade_id}")
        return GradeTally(
            grade_id=self.grade_id,
            active_count=self.active_count + other.active_count,
            masked_count=self.masked_count + other.masked_count,
            rejected_count=self.rejected_count + other.rejected_count,
            overbake_count=self.overbake_count + other.overbake_count,
            under_dry_count=self.under_dry_count + other.under_dry_count,
            over_dry_count=self.over_dry_count + other.over_dry_count,
            forced_fail_count=self.forced_fail_count + other.forced_fail_count,
            sum_wet_micro=self.sum_wet_micro + other.sum_wet_micro,
            sum_temp_micro=self.sum_temp_micro + other.sum_temp_micro,
            max_temp_micro=max(self.max_temp_micro, other.max_temp_micro),
        )

    def finalize(self, spec: GradeAcceptanceSpec) -> GradeAcceptance:
        n = self.active_count
        accepted = max(0, n - self.rejected_count)
        pass_rate = float(accepted) / n if n > 0 else 0.0
        mean_wet = self.sum_wet_micro / (n * 1_000_000_000) if n > 0 else 0.0
        mean_temp = self.sum_temp_micro / (n * 1_000_000_000) if n > 0 else 0.0
        max_temp = self.max_temp_micro / 1_000_000_000 if n > 0 else 0.0
        reasons: list[str] = []
        if n == 0:
            reasons.append("no_active_boards")
        if pass_rate < spec.min_pass_rate:
            reasons.append("pass_rate_below_minimum")
        if self.overbake_count > spec.max_overbake_boards:
            reasons.append("overbake_above_limit")
        passed = n > 0 and not reasons
        return GradeAcceptance(
            grade_id=self.grade_id,
            active_count=n,
            masked_count=self.masked_count,
            accepted_count=accepted,
            rejected_count=self.rejected_count,
            pass_rate=pass_rate,
            mean_wetness_pct=mean_wet,
            mean_exhaust_temp_c=mean_temp,
            max_exhaust_temp_c=max_temp,
            overbake_count=self.overbake_count,
            under_dry_count=self.under_dry_count,
            over_dry_count=self.over_dry_count,
            forced_fail_count=self.forced_fail_count,
            passed=passed,
            failure_reasons=tuple(reasons),
        )


@dataclass(frozen=True, slots=True)
class GradeAcceptance:
    """Per-grade acceptance outcome after a candidate strategy is applied."""

    grade_id: str
    active_count: int
    masked_count: int
    accepted_count: int
    rejected_count: int
    pass_rate: float
    mean_wetness_pct: float
    mean_exhaust_temp_c: float
    max_exhaust_temp_c: float
    overbake_count: int
    under_dry_count: int
    over_dry_count: int
    forced_fail_count: int
    passed: bool
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "grade_id": self.grade_id,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "accepted_count": self.accepted_count,
            "rejected_count": self.rejected_count,
            "pass_rate": self.pass_rate,
            "mean_wetness_pct": self.mean_wetness_pct,
            "mean_exhaust_temp_c": self.mean_exhaust_temp_c,
            "max_exhaust_temp_c": self.max_exhaust_temp_c,
            "overbake_count": self.overbake_count,
            "under_dry_count": self.under_dry_count,
            "over_dry_count": self.over_dry_count,
            "forced_fail_count": self.forced_fail_count,
            "passed": self.passed,
            "failure_reasons": list(self.failure_reasons),
        }


@dataclass(frozen=True, slots=True)
class GateResult:
    """One hard feasibility gate applied to a candidate plan."""

    gate: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"gate": self.gate, "passed": self.passed, "detail": self.detail}


@dataclass(frozen=True, slots=True)
class StrategyMetrics:
    """Resource and quality metrics produced by simulating one strategy."""

    strategy_id: str
    label: str
    changeover_duration_sec: float
    waste_board_count: int
    at_risk_board_count: int
    processed_board_count: int
    masked_board_count: int
    peak_memory_kib: float
    live_steam_untouched: bool
    rollback_reproducible: bool
    latency_within_bound: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "label": self.label,
            "changeover_duration_sec": self.changeover_duration_sec,
            "waste_board_count": self.waste_board_count,
            "at_risk_board_count": self.at_risk_board_count,
            "processed_board_count": self.processed_board_count,
            "masked_board_count": self.masked_board_count,
            "peak_memory_kib": self.peak_memory_kib,
            "live_steam_untouched": self.live_steam_untouched,
            "rollback_reproducible": self.rollback_reproducible,
            "latency_within_bound": self.latency_within_bound,
        }


@dataclass(frozen=True, slots=True)
class ChangeoverCandidate:
    """Fully evaluated strategy candidate with its gates and objective cost."""

    strategy: ChangeoverStrategy
    metrics: StrategyMetrics
    grade_acceptances: tuple[GradeAcceptance, ...]
    gates: tuple[GateResult, ...]
    feasible: bool
    objective_cost: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy.value,
            "metrics": self.metrics.to_dict(),
            "grade_acceptances": [g.to_dict() for g in self.grade_acceptances],
            "gates": [g.to_dict() for g in self.gates],
            "feasible": self.feasible,
            "objective_cost": self.objective_cost,
        }


@dataclass(frozen=True, slots=True)
class ChangeoverPolicy:
    """Tunable planning assumptions and hard acceptance gates."""

    grade_split_overhead_sec: float = 60.0
    grade_split_purge_sec: float = 180.0
    fast_cut_overhead_sec: float = 30.0
    fast_cut_shock_window_sec: float = 60.0
    # Boards that straddle an abrupt whole-recipe cut are baked under the wrong
    # thermal profile: this many at the head and the same at the tail of the cut.
    fast_cut_straddle_boards: int = 2
    latency_bound_sec: float = 1_800.0
    max_waste_boards: int = 8
    min_grade_pass_rate: float = 0.98
    memory_bound_kib: float = 4_096.0
    waste_weight: float = 1.0
    time_weight: float = 1.0
    quality_weight: float = 10.0


@dataclass(frozen=True, slots=True)
class AdjudicationDecision:
    """Auditable changeover decision with the full evidence trail."""

    changeover_key: str
    active_rule_version: str
    from_grade: str
    to_grade: str
    chosen_strategy: str | None
    feasible: bool
    rationale: str
    candidates: tuple[ChangeoverCandidate, ...]
    mixed_batch_invariance_passed: bool
    memory_bounded: bool
    evidence_digest: str
    recorded_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "changeover_key": self.changeover_key,
            "active_rule_version": self.active_rule_version,
            "from_grade": self.from_grade,
            "to_grade": self.to_grade,
            "chosen_strategy": self.chosen_strategy,
            "feasible": self.feasible,
            "rationale": self.rationale,
            "mixed_batch_invariance_passed": self.mixed_batch_invariance_passed,
            "memory_bounded": self.memory_bounded,
            "evidence_digest": self.evidence_digest,
            "recorded_at": self.recorded_at,
            "candidates": [c.to_dict() for c in self.candidates],
        }


@dataclass(frozen=True, slots=True)
class MixedBatchInvarianceReport:
    """Equality proof that splitting a mixed batch by zone / shuffling it is safe."""

    batches: int
    whole_digest: str
    split_digest: str
    shuffled_digest: str
    max_abs_delta: float
    masked_zero_contribution: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "batches": self.batches,
            "whole_digest": self.whole_digest,
            "split_digest": self.split_digest,
            "shuffled_digest": self.shuffled_digest,
            "max_abs_delta": self.max_abs_delta,
            "masked_zero_contribution": self.masked_zero_contribution,
            "passed": self.passed,
        }


@dataclass(frozen=True, slots=True)
class MemoryGrowthReport:
    """Streaming reduction memory footprint and bounded-growth check."""

    small_items: int
    large_items: int
    small_peak_kib: float
    large_peak_kib: float
    bytes_per_item: float
    bounded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "small_items": self.small_items,
            "large_items": self.large_items,
            "small_peak_kib": self.small_peak_kib,
            "large_peak_kib": self.large_peak_kib,
            "bytes_per_item": self.bytes_per_item,
            "bounded": self.bounded,
        }
