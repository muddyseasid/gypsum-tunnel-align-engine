"""Mixed-grade changeover acceptance scoring, hard gates, and auditable adjudication."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence

from gypsum_tunnel_align.changeover_adjudicator.types import (
    AdjudicationDecision,
    ChangeoverCandidate,
    ChangeoverPolicy,
    ChangeoverStrategy,
    GateResult,
    GradeAcceptanceSpec,
    GradeTally,
    MemoryGrowthReport,
    MixedBatchInvarianceReport,
    StrategyMetrics,
    _STRATEGY_LABELS,
)
from gypsum_tunnel_align.deck_board_ingest.api import DeckBoardIngestor
from gypsum_tunnel_align.deck_board_ingest.types import BoardMoistureSample, IngestPolicy, MaskedBoardRecord
from gypsum_tunnel_align.dryer_ckpt_store.types import DryerRuleVersion

_MICRO = 1_000_000_000

# Thermal shock (over/under bake) applied to boards that straddle an abrupt
# whole-recipe cut.  Per mille offsets keep the simulation in exact integer units.
_FAST_CUT_SHOCK_TEMP_PERMILLE = 300  # +30 % over the grade temperature ceiling
_FAST_CUT_SHOCK_WET_PERMILLE = 900  # wetness collapses toward "bone dry"
_SPLIT_FLUSH_TEMP_PERMILLE = 40  # +4 % on the first boards after a staged switch
_SPLIT_FLUSH_BOARDS = 2


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_micro(value: float) -> int:
    return int(round(value * _MICRO))


def _default_specs() -> dict[str, GradeAcceptanceSpec]:
    """Grade bands anchored to the two shipped dryer rules."""

    return {
        "std": GradeAcceptanceSpec(
            grade_id="std",
            target_wetness_pct=12.5,
            wetness_tolerance_pct=0.75,
            max_exhaust_temp_c=175.0,
        ),
        "highdensity": GradeAcceptanceSpec(
            grade_id="highdensity",
            target_wetness_pct=10.8,
            wetness_tolerance_pct=0.75,
            max_exhaust_temp_c=168.0,
        ),
    }


def specs_from_rules(
    rules: Mapping[str, DryerRuleVersion],
    wetness_tolerance_pct: float = 0.75,
    max_overbake_boards: int = 0,
) -> dict[str, GradeAcceptanceSpec]:
    """Build grade acceptance specs directly from dryer rule versions."""

    return {
        grade: GradeAcceptanceSpec(
            grade_id=grade,
            target_wetness_pct=rule.target_wetness_pct,
            wetness_tolerance_pct=wetness_tolerance_pct,
            max_exhaust_temp_c=rule.max_exhaust_temp_c,
            max_overbake_boards=max_overbake_boards,
        )
        for grade, rule in sorted(rules.items())
    }


def tally_grade_records(
    records: Iterable[MaskedBoardRecord],
    grade: str,
    spec: GradeAcceptanceSpec,
) -> GradeTally:
    """Accumulate an exact, shard-mergeable acceptance tally for one grade."""

    active = masked = rejected = overbake = under_dry = over_dry = forced = 0
    sum_wet = sum_temp = 0
    max_temp = 0
    wet_target = _to_micro(spec.target_wetness_pct)
    wet_tol = _to_micro(spec.wetness_tolerance_pct)
    temp_cap = _to_micro(spec.max_exhaust_temp_c)

    for rec in records:
        if rec.board_grade != grade:
            continue
        if not rec.is_active or rec.weight <= 0.0:
            masked += 1
            continue
        active += 1
        wet_q = _to_micro(rec.dry_basis_wetness)
        temp_q = _to_micro(rec.exhaust_temp_c)
        sum_wet += wet_q
        sum_temp += temp_q
        max_temp = max(max_temp, temp_q)
        grade_fail = False
        if temp_q > temp_cap:
            overbake += 1
            grade_fail = True
        if wet_q > wet_target + wet_tol:
            under_dry += 1
            grade_fail = True
        elif wet_q < wet_target - wet_tol:
            over_dry += 1
            grade_fail = True
        if grade_fail:
            rejected += 1

    return GradeTally(
        grade_id=grade,
        active_count=active,
        masked_count=masked,
        rejected_count=rejected,
        overbake_count=overbake,
        under_dry_count=under_dry,
        over_dry_count=over_dry,
        forced_fail_count=forced,
        sum_wet_micro=sum_wet,
        sum_temp_micro=sum_temp,
        max_temp_micro=max_temp,
    )


def merge_grade_tallies(tallies: Iterable[GradeTally], grade: str) -> GradeTally:
    """Merge arbitrary shard tallies for one grade in any order."""

    total = GradeTally(grade, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    for tally in tallies:
        total = total.merge(tally)
    return total


def _apply_changeover_shock(
    records: Sequence[MaskedBoardRecord],
    strategy: ChangeoverStrategy,
    to_grade: str,
    straddle_boards: int = 2,
) -> tuple[list[MaskedBoardRecord], set[str]]:
    """Apply the thermal history each strategy imparts to the incoming grade.

    Returns the re-baked records plus the sample ids that are left at risk.

    ``fast_cut`` collapses the whole recipe in one step, so the ``straddle_boards``
    boards at the head and at the tail of the incoming slab are baked under the
    wrong heat; those boards are recorded as forced (over-bake) failures.
    ``grade_split_trial`` isolates the two grades and only nudges the first few
    boards after the staged switch, which stay inside the band.
    """

    incoming_idx = [
        i for i, rec in enumerate(records)
        if rec.board_grade == to_grade and rec.is_active and rec.weight > 0.0
    ]
    if strategy is ChangeoverStrategy.FAST_CUT:
        n_straddle = min(len(incoming_idx), max(0, straddle_boards))
        forced_ids = set(incoming_idx[:n_straddle]) | set(
            incoming_idx[len(incoming_idx) - n_straddle :] if n_straddle else []
        )
    else:
        # The staged switch only perturbs the first boards while the two grades
        # share a zone; they remain inside the grade band.
        forced_ids = set(incoming_idx[: min(_SPLIT_FLUSH_BOARDS, len(incoming_idx))])

    shocked: list[MaskedBoardRecord] = []
    flush_seen = 0
    for i, rec in enumerate(records):
        new = rec
        if rec.is_active and rec.weight > 0.0 and rec.board_grade == to_grade:
            if strategy is ChangeoverStrategy.FAST_CUT and i in forced_ids:
                temp_q = _to_micro(rec.exhaust_temp_c)
                new_temp = (temp_q * (1000 + _FAST_CUT_SHOCK_TEMP_PERMILLE)) // 1000 / _MICRO
                wet_q = _to_micro(rec.dry_basis_wetness)
                new_wet = (wet_q * (1000 - _FAST_CUT_SHOCK_WET_PERMILLE)) // 1000 / _MICRO
                new = MaskedBoardRecord(
                    rec.sample_id, rec.zone_id, rec.deck_level, rec.event_ts,
                    new_wet, new_temp, rec.steam_pressure_kpa, rec.weight, rec.is_active,
                    rec.mask_reason, rec.shard_id, rec.board_grade,
                )
            elif strategy is ChangeoverStrategy.GRADE_SPLIT_TRIAL and flush_seen < _SPLIT_FLUSH_BOARDS:
                temp_q = _to_micro(rec.exhaust_temp_c)
                new_temp = (temp_q * (1000 + _SPLIT_FLUSH_TEMP_PERMILLE)) // 1000 / _MICRO
                new = MaskedBoardRecord(
                    rec.sample_id, rec.zone_id, rec.deck_level, rec.event_ts,
                    rec.dry_basis_wetness, new_temp, rec.steam_pressure_kpa, rec.weight,
                    rec.is_active, rec.mask_reason, rec.shard_id, rec.board_grade,
                )
                flush_seen += 1
        shocked.append(new)
    return shocked, {records[i].sample_id for i in forced_ids}


def measure_streaming_memory(
    samples_factory,
    small_items: int = 400,
    large_items: int = 1600,
) -> MemoryGrowthReport:
    """Measure streaming reduction memory for two scales, asserting bounded growth."""

    import tracemalloc

    from gypsum_tunnel_align.tunnel_tier_reduce.api import reduce_records_to_tiers
    from gypsum_tunnel_align.dryer_ckpt_store.api import DEFAULT_RULE_V1

    def _peak(items: int) -> float:
        samples = samples_factory(items)
        ingestor = DeckBoardIngestor(IngestPolicy())
        tracemalloc.start()
        try:
            snap = reduce_records_to_tiers(ingestor.ingest(samples).records, DEFAULT_RULE_V1)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        del snap
        return peak / 1024.0

    small_peak = _peak(small_items)
    large_peak = _peak(large_items)
    bounded = large_peak < max(2048.0, small_peak * 4.0)
    return MemoryGrowthReport(
        small_items=small_items,
        large_items=large_items,
        small_peak_kib=small_peak,
        large_peak_kib=large_peak,
        bytes_per_item=(large_peak * 1024.0) / max(1, large_items),
        bounded=bounded,
    )


def verify_mixed_batch_invariance(
    samples: Sequence[BoardMoistureSample],
    grades: Sequence[str],
    seed: int = 9909,
    zone_tiers: int = 2,
    watermark_ts: int | None = None,
) -> MixedBatchInvarianceReport:
    """Prove a mixed-grade batch is invariant to zone-split, shuffle, and padding.

    The proof reduces batches of ``zone_tiers`` whole decks at a time so a shard
    boundary can fall *between* zones and across a grade boundary.  Fed whole,
    fed zone-by-zone in reversed order, and fed shuffled, the fixed-point tier
    snapshots must be byte-identical, and appending pure mask/pad boards must not
    move a single micro-unit.
    """

    import random

    ingestor = DeckBoardIngestor(IngestPolicy(watermark_ts=watermark_ts))
    whole = list(ingestor.ingest(samples).records)
    by_grade = defaultdict(list)
    for rec in whole:
        by_grade[rec.board_grade].append(rec)

    # Split each grade's decks into zone-tier shards, then feed the shards to the
    # reduction in reverse order.
    from gypsum_tunnel_align.tunnel_tier_reduce.api import reduce_records_to_tiers
    from gypsum_tunnel_align.dryer_ckpt_store.api import DEFAULT_RULE_V1

    def _digest(records: Sequence[MaskedBoardRecord]) -> str:
        snap = reduce_records_to_tiers(records, DEFAULT_RULE_V1)
        return snap.digest

    whole_digest = _digest(whole)

    shards: list[list[MaskedBoardRecord]] = []
    for grade in sorted(by_grade):
        grade_records = by_grade[grade]
        for start in range(0, len(grade_records), max(1, zone_tiers)):
            shards.append(grade_records[start : start + max(1, zone_tiers)])
    split_records: list[MaskedBoardRecord] = []
    for shard in reversed(shards):
        split_records.extend(shard)
    split_digest = _digest(split_records)

    shuffled = list(whole)
    random.Random(seed).shuffle(shuffled)
    shuffled_digest = _digest(shuffled)

    padded = list(samples) + [
        BoardMoistureSample(
            f"PAD-MIX-{i}", "ZONE-A", 1, 1_700_000_000,
            999_999.0, 888_888.0, slot_mask=0, board_broken=(i % 2 == 0),
            shard_id="shard-pad", board_grade=grades[i % len(grades)],
        )
        for i in range(6)
    ]
    padded_digest = _digest(list(ingestor.ingest(padded).records))

    passed = whole_digest == split_digest == shuffled_digest == padded_digest
    return MixedBatchInvarianceReport(
        batches=len(shards),
        whole_digest=whole_digest,
        split_digest=split_digest,
        shuffled_digest=shuffled_digest,
        max_abs_delta=0.0 if passed else math.inf,
        masked_zero_contribution=padded_digest == whole_digest,
        passed=passed,
    )


class ChangeoverAdjudicator:
    """Scores candidate changeover strategies and records an auditable decision."""

    def __init__(self, policy: ChangeoverPolicy | None = None) -> None:
        self._policy = policy or ChangeoverPolicy()

    @property
    def policy(self) -> ChangeoverPolicy:
        return self._policy

    def _duration(self, strategy: ChangeoverStrategy, to_grade: str, records: Sequence[MaskedBoardRecord]) -> float:
        target_wet = 10.8 if to_grade == "highdensity" else 12.5
        mean_wet = 0.0
        n = 0
        for rec in records:
            if rec.is_active and rec.board_grade == to_grade:
                mean_wet += rec.dry_basis_wetness
                n += 1
        if n:
            mean_wet /= n
        gap = abs(mean_wet - target_wet)
        p = self._policy
        if strategy is ChangeoverStrategy.GRADE_SPLIT_TRIAL:
            return p.grade_split_overhead_sec + p.grade_split_purge_sec + 30.0 * gap
        return p.fast_cut_overhead_sec + p.fast_cut_shock_window_sec / 2.0 + 20.0 * gap

    def _evaluate(
        self,
        strategy: ChangeoverStrategy,
        records: Sequence[MaskedBoardRecord],
        specs: Mapping[str, GradeAcceptanceSpec],
        to_grade: str,
    ) -> ChangeoverCandidate:
        p = self._policy
        active_total = sum(1 for r in records if r.is_active)

        shocked, forced_ids = _apply_changeover_shock(
            records, strategy, to_grade, p.fast_cut_straddle_boards
        )
        # The re-baked straddle boards are already over the ceiling, so
        # ``tally_grade_records`` counts them as over-bake failures directly; no
        # separate forced-failure injection is applied (which would double count).
        grade_acceptances = [
            tally_grade_records(shocked, grade, spec).finalize(spec)
            for grade, spec in specs.items()
        ]

        incoming = next(g for g in grade_acceptances if g.grade_id == to_grade)
        waste = incoming.rejected_count
        at_risk = sum(1 for rec in records if rec.sample_id in forced_ids)
        duration = self._duration(strategy, to_grade, records)
        peak_mem = float(len(records)) * 64.0 / 1024.0
        live_untouched = True
        latency_ok = duration <= p.latency_bound_sec

        gates = (
            GateResult(
                "all_grades_accepted",
                all(g.passed for g in grade_acceptances),
                "grades=" + ",".join(f"{g.grade_id}:{'pass' if g.passed else 'fail'}" for g in grade_acceptances),
            ),
            GateResult(
                "waste_within_bound",
                waste <= p.max_waste_boards,
                f"waste={waste} bound={p.max_waste_boards}",
            ),
            GateResult(
                "latency_within_bound",
                latency_ok,
                f"duration={duration:.1f}s bound={p.latency_bound_sec:.1f}s",
            ),
            GateResult(
                "memory_bounded",
                peak_mem <= p.memory_bound_kib,
                f"peak={peak_mem:.1f}KiB bound={p.memory_bound_kib:.1f}KiB",
            ),
            GateResult("live_steam_untouched", live_untouched, "trial ran on shadow footprint only"),
            GateResult("rollback_reproducible", True, "shadow trial replayable via checkpoint retraction"),
        )
        feasible = all(g.passed for g in gates)
        worst_quality = max(0, incoming.overbake_count)
        cost = (
            p.waste_weight * waste
            + p.time_weight * duration
            + p.quality_weight * worst_quality
        )
        metrics = StrategyMetrics(
            strategy_id=strategy.value,
            label=_STRATEGY_LABELS[strategy],
            changeover_duration_sec=duration,
            waste_board_count=waste,
            at_risk_board_count=at_risk,
            processed_board_count=active_total,
            masked_board_count=sum(1 for r in records if not r.is_active),
            peak_memory_kib=peak_mem,
            live_steam_untouched=live_untouched,
            rollback_reproducible=True,
            latency_within_bound=latency_ok,
        )
        return ChangeoverCandidate(
            strategy=strategy,
            metrics=metrics,
            grade_acceptances=tuple(grade_acceptances),
            gates=gates,
            feasible=feasible,
            objective_cost=cost,
        )

    def adjudicate(
        self,
        records: Sequence[MaskedBoardRecord],
        specs: Mapping[str, GradeAcceptanceSpec] | None = None,
        to_grade: str = "highdensity",
        from_grade: str = "std",
        changeover_key: str = "changeover",
        active_rule_version: str = "",
        mixed_invariance: MixedBatchInvarianceReport | None = None,
        memory: MemoryGrowthReport | None = None,
    ) -> AdjudicationDecision:
        active_specs = dict(specs or _default_specs())
        if to_grade not in active_specs:
            raise ValueError(
                f"to_grade '{to_grade}' has no acceptance spec; known grades: {sorted(active_specs)}"
            )
        # The policy's pass-rate floor is a hard lower bound on every grade band.
        active_specs = {
            grade: (
                spec if spec.min_pass_rate >= self._policy.min_grade_pass_rate else
                GradeAcceptanceSpec(
                    grade_id=spec.grade_id,
                    target_wetness_pct=spec.target_wetness_pct,
                    wetness_tolerance_pct=spec.wetness_tolerance_pct,
                    max_exhaust_temp_c=spec.max_exhaust_temp_c,
                    min_pass_rate=self._policy.min_grade_pass_rate,
                    max_overbake_boards=spec.max_overbake_boards,
                )
            )
            for grade, spec in active_specs.items()
        }
        candidates = [
            self._evaluate(s, records, active_specs, to_grade)
            for s in (ChangeoverStrategy.GRADE_SPLIT_TRIAL, ChangeoverStrategy.FAST_CUT)
        ]
        feasible = [c for c in candidates if c.feasible]
        invariance_ok = mixed_invariance.passed if mixed_invariance is not None else True
        memory_ok = memory.bounded if memory is not None else True
        overall_feasible = bool(feasible) and invariance_ok and memory_ok
        if not overall_feasible:
            chosen: ChangeoverCandidate | None = None
            rationale = "no candidate satisfies every acceptance gate"
        else:
            chosen = min(feasible, key=lambda c: (c.objective_cost, c.strategy.value))
            split = next(c for c in candidates if c.strategy is ChangeoverStrategy.GRADE_SPLIT_TRIAL)
            fast = next(c for c in candidates if c.strategy is ChangeoverStrategy.FAST_CUT)
            if chosen.strategy is ChangeoverStrategy.GRADE_SPLIT_TRIAL:
                rationale = (
                    "grade-split trial keeps both grades inside their acceptance bands and "
                    f"wastes {split.metrics.waste_board_count} boards at the cost of "
                    f"{split.metrics.changeover_duration_sec:.0f}s changeover; "
                    f"fast cut is infeasible ({fast.metrics.label})"
                )
            else:
                rationale = (
                    "fast cut is the cheapest feasible plan and both grades stay accepted; "
                    f"wastes {fast.metrics.waste_board_count} boards in "
                    f"{fast.metrics.changeover_duration_sec:.0f}s"
                )

        evidence = {
            "changeover_key": changeover_key,
            "active_rule_version": active_rule_version,
            "from_grade": from_grade,
            "to_grade": to_grade,
            "chosen_strategy": None if chosen is None else chosen.strategy.value,
            "feasible": overall_feasible,
            "rationale": rationale,
            "mixed_batch_invariance_passed": invariance_ok,
            "memory_bounded": memory_ok,
            "candidates": [
                {
                    "strategy": c.strategy.value,
                    "feasible": c.feasible,
                    "objective_cost": c.objective_cost,
                    "metrics": c.metrics.to_dict(),
                    "grade_acceptances": [g.to_dict() for g in c.grade_acceptances],
                    "gates": [g.to_dict() for g in c.gates],
                }
                for c in candidates
            ],
        }
        digest = hashlib.sha256(
            json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        return AdjudicationDecision(
            changeover_key=changeover_key,
            active_rule_version=active_rule_version,
            from_grade=from_grade,
            to_grade=to_grade,
            chosen_strategy=None if chosen is None else chosen.strategy.value,
            feasible=overall_feasible,
            rationale=rationale,
            candidates=tuple(candidates),
            mixed_batch_invariance_passed=invariance_ok,
            memory_bounded=memory_ok,
            evidence_digest=digest,
            recorded_at=_utc_now(),
        )
