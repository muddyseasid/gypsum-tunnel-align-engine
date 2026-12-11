"""End-to-end orchestrator propagating active rule versions across all drying tunnel modules."""

from __future__ import annotations

from typing import Any, Sequence

from gypsum_tunnel_align.board_batch_replay.api import verify_five_mode_parity
from gypsum_tunnel_align.calcine_drift_guard.api import CalcineDriftGuard
from gypsum_tunnel_align.changeover_adjudicator.api import (
    ChangeoverAdjudicator,
    ChangeoverPolicy,
    specs_from_rules,
    verify_mixed_batch_invariance,
)
from gypsum_tunnel_align.changeover_adjudicator.types import GradeAcceptanceSpec, MixedBatchInvarianceReport
from gypsum_tunnel_align.core_wetness_align.api import CoreWetnessAligner
from gypsum_tunnel_align.deck_board_ingest.api import (
    DeckBoardIngestor,
    make_synthetic_deck_samples,
    make_synthetic_mixed_grade_samples,
)
from gypsum_tunnel_align.deck_board_ingest.types import BoardMoistureSample, IngestPolicy, MaskedBoardRecord
from gypsum_tunnel_align.dryer_ckpt_store.api import DryerCheckpointStore
from gypsum_tunnel_align.dryer_ckpt_store.types import DryerRuleVersion
from gypsum_tunnel_align.steam_valve_step.api import SteamValveController
from gypsum_tunnel_align.tunnel_tier_reduce.api import (
    accumulator_from_checkpoint,
    accumulator_to_delta,
    merge_tier_maps,
    reduce_records_to_tiers,
)
from gypsum_tunnel_align.tunnel_tier_reduce.types import TierReductionSnapshot


class GypsumTunnelOrchestrator:
    """Coordinates ingestion, alignment, fixed-point tier reduction, valve control, and drift guard."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._store = DryerCheckpointStore(db_path=db_path)
        self._ingestor = DeckBoardIngestor()
        self._aligner = CoreWetnessAligner()
        self._drift_guard = CalcineDriftGuard()
        self._valve_controller = SteamValveController(self._store.get_active_rule())
        self._last_watermark_ts: int | None = None
        self._last_quarantined_count: int = 0
        self._changeover_adjudicator = ChangeoverAdjudicator()

    def close(self) -> None:
        self._store.close()

    @property
    def store(self) -> DryerCheckpointStore:
        return self._store

    def _hydrate_snapshot(self, rule_version: str) -> TierReductionSnapshot:
        rows = self._store.load_tier_checkpoints(rule_version)
        acc_map = {
            (r.zone_id, r.deck_level, r.board_grade): accumulator_from_checkpoint(r)
            for r in rows if r.active_count > 0
        }
        return merge_tier_maps([acc_map], rule_version)

    def _rule_by_version(self, rule_version: str | None) -> tuple[DryerRuleVersion, DryerRuleVersion]:
        active = self._store.get_active_rule()
        if self._valve_controller.rule.rule_version != active.rule_version:
            self._valve_controller.switch_rule(active)
        if rule_version is None or rule_version == active.rule_version:
            return (active, active)
        target = next((r for r in self._store.list_rule_versions() if r.rule_version == rule_version), active)
        return (active, target)

    def submit_deck_batch(
        self, batch_key: str, samples: Sequence[BoardMoistureSample],
        watermark_ts: int | None = None, expected_lock_epoch: int | None = None, apply_valve_step: bool = True,
        board_grade: str | None = None, commit: bool = True,
    ) -> dict[str, Any]:
        """Ingest, align, reduce, persist, step steam valves, and evaluate calcination drift.

        When ``board_grade`` is supplied it is stamped onto every sample that does
        not already carry a grade, so a mixed-grade changeover batch can be split
        by zone and replayed without any policy field being lost.  ``commit=False``
        evaluates the batch in shadow mode and leaves the live steam valves and
        persisted checkpoints untouched.
        """
        active_rule, _ = self._rule_by_version(None)
        if board_grade is not None:
            samples = [
                s if s.board_grade else BoardMoistureSample(
                    s.sample_id, s.zone_id, s.deck_level, s.event_ts, s.dry_basis_wetness,
                    s.exhaust_temp_c, s.steam_pressure_kpa, s.slot_active, s.board_broken,
                    s.slot_mask, s.shard_id, s.batch_key, board_grade,
                )
                for s in samples
            ]
        ingest_report = self._ingestor.ingest(samples, policy=IngestPolicy(watermark_ts=watermark_ts))
        self._last_watermark_ts = watermark_ts
        self._last_quarantined_count = len(ingest_report.quarantined_future_ids)

        align_result = self._aligner.align(ingest_report.records, active_rule)
        batch_snap = reduce_records_to_tiers(ingest_report.records, active_rule)
        deltas = [accumulator_to_delta(acc) for _, acc in sorted(batch_snap.accumulators.items())]
        if not commit:
            return {
                "active_rule_version": active_rule.rule_version,
                "shadow": True,
                "committed": False,
                "ingest": ingest_report.to_dict(),
                "alignment": {
                    "rule_version": align_result.rule_version,
                    "zero_variance_zones": list(align_result.zero_variance_zones),
                    "empty_zones": list(align_result.empty_zones),
                },
                "tiers": batch_snap.to_dict(),
                "valve_step": None,
                "valve_state": self._valve_controller.current_state().to_dict(),
                "checkpoint_digest": batch_snap.digest,
            }
        commit_outcome = self._store.commit_tier_deltas(
            batch_key, active_rule.rule_version, deltas, ingest_report.digest, expected_lock_epoch
        )

        valve_step_dict: dict[str, Any] | None = None
        if not commit_outcome.idempotent_replay:
            self._valve_controller.accumulate_snapshot(batch_snap)
            if apply_valve_step:
                valve_step_dict = self._valve_controller.apply_step().to_dict()

        full_snap = self._hydrate_snapshot(active_rule.rule_version)
        drift_report = self._drift_guard.evaluate(full_snap, active_rule)
        return {
            "active_rule_version": active_rule.rule_version,
            "lock_epoch": commit_outcome.lock_epoch,
            "commit": commit_outcome.to_dict(),
            "ingest": ingest_report.to_dict(),
            "alignment": {
                "rule_version": align_result.rule_version,
                "zero_variance_zones": list(align_result.zero_variance_zones),
                "empty_zones": list(align_result.empty_zones),
            },
            "tiers": full_snap.to_dict(),
            "valve_step": valve_step_dict,
            "valve_state": self._valve_controller.current_state().to_dict(),
            "calcine_drift": drift_report.to_dict(),
            "checkpoint_digest": commit_outcome.checkpoint_digest,
        }

    def retract_deck_batch(self, batch_key: str, rule_version: str | None = None) -> dict[str, Any]:
        """Retract a previously committed late-arriving batch with exact integer subtraction."""
        _, target_rule = self._rule_by_version(rule_version)
        outcome = self._store.retract_commit(batch_key, target_rule.rule_version)
        full_snap = self._hydrate_snapshot(target_rule.rule_version)
        drift_report = self._drift_guard.evaluate(full_snap, target_rule)
        return {
            "retract": outcome.to_dict(),
            "tiers": full_snap.to_dict(),
            "calcine_drift": drift_report.to_dict(),
            "checkpoint_digest": outcome.checkpoint_digest,
        }

    def rollback_rule_version(self, target_version: str, expected_lock_epoch: int | None = None) -> dict[str, Any]:
        """Switch or roll back active dryer rule version and isolate stale accumulators."""
        new_rule = self._store.switch_active_rule(target_version, expected_lock_epoch)
        valve_state = self._valve_controller.switch_rule(new_rule)
        full_snap = self._hydrate_snapshot(new_rule.rule_version)
        drift_report = self._drift_guard.evaluate(full_snap, new_rule)
        return {
            "active_rule": new_rule.to_dict(),
            "valve_state": valve_state.to_dict(),
            "tiers": full_snap.to_dict(),
            "calcine_drift": drift_report.to_dict(),
            "checkpoint_digest": self._store.version_digest(new_rule.rule_version),
        }

    def get_state(self, rule_version: str | None = None) -> dict[str, Any]:
        """Query current active rule, tier checkpoints, valve openings, and calcine risk."""
        active_rule, target_rule = self._rule_by_version(rule_version)
        snap = self._hydrate_snapshot(target_rule.rule_version)
        drift = self._drift_guard.evaluate(snap, target_rule)
        commits = self._store.list_commits(target_rule.rule_version)
        return {
            "active_rule_version": active_rule.rule_version,
            "queried_rule_version": target_rule.rule_version,
            "rule": target_rule.to_dict(),
            "available_rules": [r.rule_version for r in self._store.list_rule_versions()],
            "commit_count": len(commits),
            "active_commit_count": sum(1 for c in commits if not c["retracted"]),
            "checkpoint_digest": self._store.version_digest(target_rule.rule_version),
            "last_watermark_ts": self._last_watermark_ts,
            "last_quarantined_count": self._last_quarantined_count,
            "tiers": snap.to_dict(),
            "valve_state": self._valve_controller.current_state().to_dict(),
            "calcine_drift": drift.to_dict(),
        }

    def reconcile(self, rule_version: str | None = None) -> dict[str, Any]:
        """Reconcile persisted commits against materialized tier checkpoints and parity check."""
        _, target_rule = self._rule_by_version(rule_version)
        commits = self._store.list_commits(target_rule.rule_version)
        expected_active = sum(int(c["record_count"]) for c in commits if not bool(c["retracted"]))
        snap = self._hydrate_snapshot(target_rule.rule_version)
        probe = make_synthetic_deck_samples(count=24, seed=9909, include_faults=True)
        parity = verify_five_mode_parity(probe, target_rule, 4, 9909, 1_700_000_000 + 24 * 5)
        return {
            "rule_version": target_rule.rule_version,
            "counts_reconciled": snap.total_active_count == expected_active,
            "expected_active_records": expected_active,
            "checkpoint_active_records": snap.total_active_count,
            "checkpoint_digest": self._store.version_digest(target_rule.rule_version),
            "snapshot_digest": snap.digest,
            "commit_ledger": commits,
            "parity_probe": parity.to_dict(),
        }

    def _grade_specs(self) -> dict[str, GradeAcceptanceSpec]:
        """Derive per-grade acceptance bands from the registered dryer rules."""

        rule_map = {}
        for rule in self._store.list_rule_versions():
            if rule.rule_version == "v1.0-std-gypsum":
                rule_map["std"] = rule
            elif rule.rule_version == "v2.0-high-density":
                rule_map["highdensity"] = rule
        if not rule_map:
            rule_map = {"std": self._store.get_active_rule()}
        return specs_from_rules(rule_map)

    def adjudicate_changeover(
        self,
        records: Sequence[MaskedBoardRecord],
        from_grade: str = "std",
        to_grade: str = "highdensity",
        changeover_key: str = "changeover",
        policy: ChangeoverPolicy | None = None,
        mixed_invariance: MixedBatchInvarianceReport | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Score both changeover strategies, choose one, and record the evidence.

        The decision is judged against the acceptance bands of *both* grades at
        the same time.  A strategy is feasible only when every grade stays inside
        its wetness and exhaust-temperature band, waste stays under the board
        budget, the changeover latency stays under the bound, memory stays
        bounded, and the live steam/rollback isolation gates hold.  The chosen
        plan is persisted with its full evidence trail so the decision is
        reproducible after the fact.
        """

        adjudicator = ChangeoverAdjudicator(policy or self._changeover_adjudicator.policy)
        active_rule = self._store.get_active_rule()
        decision = adjudicator.adjudicate(
            records,
            specs=self._grade_specs(),
            to_grade=to_grade,
            from_grade=from_grade,
            changeover_key=changeover_key,
            active_rule_version=active_rule.rule_version,
            mixed_invariance=mixed_invariance,
        )
        payload = decision.to_dict()
        if persist:
            payload["persistence"] = self._store.record_changeover_decision(payload)
        return payload

    def run_changeover_trial(
        self,
        samples: Sequence[BoardMoistureSample],
        from_grade: str = "std",
        to_grade: str = "highdensity",
        changeover_key: str = "changeover",
        seed: int = 9909,
        policy: ChangeoverPolicy | None = None,
        watermark_ts: int | None = None,
    ) -> dict[str, Any]:
        """Run an online changeover trial without disturbing live steam control.

        The trial (1) ingests the mixed-grade batch, (2) proves the mixed batch is
        invariant to zone-splitting and shuffling, (3) evaluates both strategies in
        shadow mode using ``commit=False`` so no checkpoint or valve state moves,
        (4) adjudicates a decision with full evidence, and (5) confirms the live
        checkpoint digest and valve state are byte-identical before and after.
        """

        active_rule = self._store.get_active_rule()
        digest_before = self._store.version_digest(active_rule.rule_version)
        valve_before = self._valve_controller.current_state().to_dict()

        # (1) Evaluate the mixed batch live-but-shadowed (no persist, no valve step).
        shadow_submission = self.submit_deck_batch(
            f"{changeover_key}-shadow", samples, watermark_ts=watermark_ts,
            apply_valve_step=False, commit=False,
        )
        ingest_report = self._ingestor.ingest(samples, policy=IngestPolicy(watermark_ts=watermark_ts))

        # (2) Mixed-batch / zone-split / shuffle / pad invariance.
        grades = tuple(sorted({r.board_grade for r in ingest_report.records if r.board_grade})) or (from_grade, to_grade)
        invariance = verify_mixed_batch_invariance(samples, grades, seed=seed)

        # (3) Adjudicate against both grades' acceptance bands and record evidence.
        adjudicator = ChangeoverAdjudicator(policy or self._changeover_adjudicator.policy)
        decision = self.adjudicate_changeover(
            ingest_report.records, from_grade=from_grade, to_grade=to_grade,
            changeover_key=changeover_key, policy=policy, mixed_invariance=invariance,
        )

        # (4) Prove the live control footprint did not move.
        digest_after = self._store.version_digest(active_rule.rule_version)
        valve_after = self._valve_controller.current_state().to_dict()
        live_untouched = digest_before == digest_after and valve_before == valve_after

        # (5) A rollback must be reproducible: replaying the same inputs yields the
        # same evidence digest and the same chosen strategy.
        replay_decision = adjudicator.adjudicate(
            ingest_report.records, specs=self._grade_specs(), to_grade=to_grade,
            from_grade=from_grade, changeover_key=changeover_key,
            active_rule_version=active_rule.rule_version, mixed_invariance=invariance,
        )
        replay = {
            "evidence_digest": replay_decision.evidence_digest,
            "chosen_strategy": replay_decision.chosen_strategy,
            "reproducible": replay_decision.evidence_digest == decision["evidence_digest"],
        }

        return {
            "status": "ok",
            "changeover_key": changeover_key,
            "active_rule_version": active_rule.rule_version,
            "shadow_submission": {
                "ingest": shadow_submission["ingest"],
                "alignment": shadow_submission["alignment"],
                "tier_count": shadow_submission["tiers"]["tier_count"],
            },
            "mixed_batch_invariance": invariance.to_dict(),
            "decision": decision,
            "live_steam_untouched": live_untouched,
            "checkpoint_digest_before": digest_before,
            "checkpoint_digest_after": digest_after,
            "replay": replay,
        }

    def get_changeover_decisions(self) -> dict[str, Any]:
        """Return the persisted changeover decision ledger with evidence."""

        return {
            "count": len(self._store.list_changeover_decisions()),
            "decisions": self._store.list_changeover_decisions(),
        }

    def run_demo(self, seed: int = 9909) -> dict[str, Any]:
        """Execute a realistic end-to-end fiber-gypsum drying tunnel demonstration."""
        base_ts = 1_700_000_000
        samples = make_synthetic_deck_samples(count=48, seed=seed, include_faults=True, base_ts=base_ts)
        samples.append(
            BoardMoistureSample(
                f"BRD-{seed}-HOT01", "ZONE-D", 4, base_ts + 200, 7.2, 189.5, 452.0, shard_id="shard-2", batch_key=f"demo-{seed}"
            )
        )
        watermark_ts = base_ts + 48 * 5
        submission = self.submit_deck_batch(f"demo-{seed}", samples, watermark_ts=watermark_ts, apply_valve_step=True)
        active_rule = self._store.get_active_rule()
        parity = verify_five_mode_parity(samples, active_rule, 5, seed, watermark_ts)
        return {
            "status": "ok",
            "active_rule_version": active_rule.rule_version,
            "watermark_ts": watermark_ts,
            "quarantined_count": submission["ingest"]["quarantined_future_count"],
            "masked_count": submission["ingest"]["masked_count"],
            "active_count": submission["ingest"]["active_count"],
            "isolated_zones": submission["calcine_drift"]["isolated_zones"],
            "batch_parity_max_delta": max(parity.max_tier_abs_delta, parity.max_valve_abs_delta, parity.padded_isolation_delta),
            "five_mode_parity_passed": parity.passed,
            "checkpoint_digest": submission["checkpoint_digest"],
            "valve_step": submission["valve_step"],
            "calcine_drift": submission["calcine_drift"],
        }
