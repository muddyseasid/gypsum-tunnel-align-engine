"""Unit tests for mixed-grade changeover adjudication and grade-isolated reduction."""

from __future__ import annotations

import json
import random
import unittest

from gypsum_tunnel_align.changeover_adjudicator import (
    ChangeoverAdjudicator,
    ChangeoverPolicy,
    ChangeoverStrategy,
    measure_streaming_memory,
    merge_grade_tallies,
    specs_from_rules,
    tally_grade_records,
    verify_mixed_batch_invariance,
)
from gypsum_tunnel_align.deck_board_ingest import (
    BoardMoistureSample,
    DeckBoardIngestor,
    IngestPolicy,
    make_synthetic_mixed_grade_samples,
)
from gypsum_tunnel_align.dryer_ckpt_store import DEFAULT_RULE_V1, DEFAULT_RULE_V2, DryerCheckpointStore
from gypsum_tunnel_align.http_api import DryerHTTPDispatcher
from gypsum_tunnel_align.orchestrator import GypsumTunnelOrchestrator
from gypsum_tunnel_align.tunnel_tier_reduce import reduce_records_to_tiers


def _specs():
    return specs_from_rules({"std": DEFAULT_RULE_V1, "highdensity": DEFAULT_RULE_V2})


class TestGradeIsolatedReduction(unittest.TestCase):
    """Standard and high-density boards sharing a deck must not blend statistics."""

    def test_same_zone_deck_different_grades_produce_distinct_tiers(self) -> None:
        samples = [
            BoardMoistureSample("S-1", "ZONE-A", 1, 100, 12.5, 164.0, board_grade="std"),
            BoardMoistureSample("H-1", "ZONE-A", 1, 101, 10.8, 158.0, board_grade="highdensity"),
        ]
        snap = reduce_records_to_tiers(DeckBoardIngestor().ingest(samples).records, DEFAULT_RULE_V1)
        keys = {s.tier_key() for s in snap.summaries}
        self.assertEqual(keys, {("ZONE-A", 1, "std"), ("ZONE-A", 1, "highdensity")})
        self.assertEqual(snap.total_active_count, 2)
        by_grade = {s.board_grade: s for s in snap.summaries}
        self.assertAlmostEqual(by_grade["std"].wetness_mean, 12.5, delta=1e-12)
        self.assertAlmostEqual(by_grade["highdensity"].wetness_mean, 10.8, delta=1e-12)

    def test_grade_split_by_zone_and_shuffle_keeps_digest(self) -> None:
        samples = make_synthetic_mixed_grade_samples(count=28, seed=41)
        report = verify_mixed_batch_invariance(samples, ("std", "highdensity"), seed=41)
        self.assertTrue(report.passed)
        self.assertEqual(report.max_abs_delta, 0.0)
        self.assertTrue(report.masked_zero_contribution)
        self.assertEqual(report.whole_digest, report.split_digest)
        self.assertEqual(report.whole_digest, report.shuffled_digest)


class TestGradeTally(unittest.TestCase):
    """Grade tallies are exact, mergeable, and order independent."""

    def _records(self):
        return DeckBoardIngestor().ingest(
            make_synthetic_mixed_grade_samples(count=24, seed=7)
        ).records

    def test_merge_matches_whole_batch_regardless_of_split_order(self) -> None:
        records = list(self._records())
        spec = _specs()["highdensity"]
        whole = tally_grade_records(records, "highdensity", spec)

        rng = random.Random(5)
        shuffled = list(records)
        rng.shuffle(shuffled)
        parts = [tally_grade_records(shuffled[i : i + 4], "highdensity", spec) for i in range(0, len(shuffled), 4)]
        merged = merge_grade_tallies(parts, "highdensity")
        self.assertEqual(whole, merged)
        self.assertEqual(whole.finalize(spec), merged.finalize(spec))

    def test_grade_tally_ignores_other_grades_and_masks(self) -> None:
        records = list(self._records())
        spec = _specs()["std"]
        std = tally_grade_records(records, "std", spec)
        self.assertGreater(std.active_count, 0)
        # Every inactive record is counted as masked, never as active.
        self.assertEqual(std.active_count + std.masked_count, sum(1 for r in records if r.board_grade == "std"))


class TestChangeoverAdjudicator(unittest.TestCase):
    """Decision logic must obey both grades' acceptance bands and the guardrails."""

    def _records(self, seed: int = 9909, count: int = 32):
        return DeckBoardIngestor(IngestPolicy()).ingest(
            make_synthetic_mixed_grade_samples(count=count, seed=seed)
        ).records

    def test_split_trial_keeps_both_grades_accepted(self) -> None:
        adj = ChangeoverAdjudicator()
        recs = self._records()
        decision = adj.adjudicate(recs, specs=_specs(), to_grade="highdensity", from_grade="std")
        self.assertTrue(decision.feasible)
        self.assertEqual(decision.chosen_strategy, ChangeoverStrategy.GRADE_SPLIT_TRIAL.value)
        split = next(c for c in decision.candidates if c.strategy is ChangeoverStrategy.GRADE_SPLIT_TRIAL)
        self.assertTrue(all(g.passed for g in split.grade_acceptances))

    def test_fast_cut_is_rejected_for_thermal_shock(self) -> None:
        decision = ChangeoverAdjudicator().adjudicate(
            self._records(), specs=_specs(), to_grade="highdensity", from_grade="std"
        )
        fast = next(c for c in decision.candidates if c.strategy is ChangeoverStrategy.FAST_CUT)
        self.assertFalse(fast.feasible)
        incoming = next(g for g in fast.grade_acceptances if g.grade_id == "highdensity")
        self.assertIn("overbake_above_limit", incoming.failure_reasons)
        failed_gates = {g.gate for g in fast.gates if not g.passed}
        self.assertIn("all_grades_accepted", failed_gates)

    def test_fast_cut_is_chosen_when_no_straddle_boards_are_at_risk(self) -> None:
        # With no boards straddling the cut, fast cut keeps both grades accepted,
        # wastes nothing, and finishes faster, so the cost objective selects it.
        policy = ChangeoverPolicy(fast_cut_straddle_boards=0, max_waste_boards=8)
        decision = ChangeoverAdjudicator(policy).adjudicate(
            self._records(), specs=_specs(), to_grade="highdensity", from_grade="std"
        )
        self.assertTrue(decision.feasible)
        self.assertEqual(decision.chosen_strategy, ChangeoverStrategy.FAST_CUT.value)

    def test_no_feasible_candidate_when_acceptance_impossible(self) -> None:
        policy = ChangeoverPolicy(min_grade_pass_rate=1.01)  # unreachable on purpose
        decision = ChangeoverAdjudicator(policy).adjudicate(
            self._records(), specs=_specs(), to_grade="highdensity", from_grade="std"
        )
        self.assertFalse(decision.feasible)
        self.assertIsNone(decision.chosen_strategy)
        self.assertIn("no candidate", decision.rationale)

    def test_decision_evidence_digest_is_reproducible(self) -> None:
        recs = self._records()
        d1 = ChangeoverAdjudicator().adjudicate(recs, specs=_specs(), to_grade="highdensity", from_grade="std")
        d2 = ChangeoverAdjudicator().adjudicate(recs, specs=_specs(), to_grade="highdensity", from_grade="std")
        self.assertEqual(d1.evidence_digest, d2.evidence_digest)
        self.assertEqual(d1.chosen_strategy, d2.chosen_strategy)

    def test_memory_growth_is_bounded(self) -> None:
        report = measure_streaming_memory(
            lambda n: make_synthetic_mixed_grade_samples(count=n, seed=321), 300, 1200
        )
        self.assertTrue(report.bounded)
        self.assertGreater(report.large_peak_kib, 0.0)


class TestOrchestratorChangeover(unittest.TestCase):
    """The online trial must not disturb live steam control and must persist evidence."""

    def test_trial_leaves_live_control_untouched_and_is_reproducible(self) -> None:
        orch = GypsumTunnelOrchestrator(":memory:")
        try:
            samples = make_synthetic_mixed_grade_samples(count=28, seed=9909)
            before_digest = orch.store.version_digest("v1.0-std-gypsum")
            before_valve = orch.get_state()["valve_state"]

            result = orch.run_changeover_trial(samples, changeover_key="co-live")
            self.assertEqual(result["status"], "ok")
            self.assertTrue(result["live_steam_untouched"])
            self.assertTrue(result["mixed_batch_invariance"]["passed"])
            self.assertTrue(result["replay"]["reproducible"])
            self.assertEqual(result["decision"]["chosen_strategy"], "grade_split_trial")

            self.assertEqual(orch.store.version_digest("v1.0-std-gypsum"), before_digest)
            self.assertEqual(orch.get_state()["valve_state"], before_valve)
        finally:
            orch.close()

    def test_decisions_are_persisted_idempotently(self) -> None:
        orch = GypsumTunnelOrchestrator(":memory:")
        try:
            samples = make_synthetic_mixed_grade_samples(count=24, seed=17)
            records = DeckBoardIngestor().ingest(samples).records
            first = orch.adjudicate_changeover(records, changeover_key="co-p")
            second = orch.adjudicate_changeover(records, changeover_key="co-p")
            self.assertFalse(first["persistence"]["idempotent_replay"])
            self.assertTrue(second["persistence"]["idempotent_replay"])
            ledger = orch.get_changeover_decisions()
            self.assertEqual(ledger["count"], 1)
            self.assertEqual(ledger["decisions"][0]["evidence_digest"], first["evidence_digest"])
        finally:
            orch.close()

    def test_changeover_decisions_persist_across_reopen(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            db = str(Path(tmpdir) / "dryer.db")
            orch = GypsumTunnelOrchestrator(db)
            try:
                records = DeckBoardIngestor().ingest(
                    make_synthetic_mixed_grade_samples(count=20, seed=3)
                ).records
                orch.adjudicate_changeover(records, changeover_key="co-reopen")
            finally:
                orch.close()

            reopened = GypsumTunnelOrchestrator(db)
            try:
                self.assertIsNotNone(reopened.store.get_changeover_decision("co-reopen", "v1.0-std-gypsum"))
                self.assertEqual(reopened.get_changeover_decisions()["count"], 1)
            finally:
                reopened.close()

    def test_submit_by_grade_stamps_missing_grades(self) -> None:
        orch = GypsumTunnelOrchestrator(":memory:")
        try:
            samples = [
                BoardMoistureSample("G-1", "ZONE-A", 1, 100, 12.5, 164.0),
                BoardMoistureSample("G-2", "ZONE-A", 1, 101, 12.6, 165.0, board_grade="std"),
            ]
            orch.submit_deck_batch("g-batch", samples, board_grade="highdensity")
            rows = orch.store.load_tier_checkpoints("v1.0-std-gypsum")
            grades = {r.board_grade for r in rows}
            self.assertIn("highdensity", grades)  # G-1 stamped
            self.assertIn("std", grades)  # G-2 preserved
        finally:
            orch.close()

    def test_decision_is_reproducible_after_rule_switch_and_rollback(self) -> None:
        orch = GypsumTunnelOrchestrator(":memory:")
        try:
            records = DeckBoardIngestor(IngestPolicy()).ingest(
                make_synthetic_mixed_grade_samples(count=24, seed=100)
            ).records
            first = orch.adjudicate_changeover(records, changeover_key="co-switch")
            epoch = orch.store.get_active_rule().lock_epoch

            v2 = orch.rollback_rule_version(DEFAULT_RULE_V2.rule_version, expected_lock_epoch=epoch)
            v2_decision = orch.adjudicate_changeover(records, changeover_key="co-switch")
            self.assertEqual(v2_decision["active_rule_version"], DEFAULT_RULE_V2.rule_version)

            orch.rollback_rule_version(
                DEFAULT_RULE_V1.rule_version, expected_lock_epoch=v2["active_rule"]["lock_epoch"]
            )
            replayed = orch.adjudicate_changeover(records, changeover_key="co-switch")
            self.assertEqual(replayed["evidence_digest"], first["evidence_digest"])
            self.assertEqual(replayed["chosen_strategy"], first["chosen_strategy"])

            keys = {
                (d["changeover_key"], d["active_rule_version"])
                for d in orch.get_changeover_decisions()["decisions"]
            }
            self.assertEqual(len(keys), 2)  # one decision per rule version, isolated
        finally:
            orch.close()


class TestChangeoverTransport(unittest.TestCase):
    """HTTP endpoints and CLI expose the same adjudication."""

    def test_http_changeover_adjudicate_trial_and_decisions(self) -> None:
        orch = GypsumTunnelOrchestrator(":memory:")
        try:
            disp = DryerHTTPDispatcher(orch)
            samples = [s.to_dict() for s in make_synthetic_mixed_grade_samples(count=24, seed=8)]
            body = json.dumps({"changeover_key": "http-co", "samples": samples}).encode()

            code, payload = disp.dispatch("POST", "/api/v1/dryer/changeover/adjudicate", body)
            self.assertEqual(code, 200)
            self.assertEqual(payload["chosen_strategy"], "grade_split_trial")

            code_t, payload_t = disp.dispatch(
                "POST", "/api/v1/dryer/changeover/trial",
                json.dumps({"changeover_key": "http-co-t", "samples": samples}).encode(),
            )
            self.assertEqual(code_t, 200)
            self.assertTrue(payload_t["live_steam_untouched"])

            code_d, payload_d = disp.dispatch("GET", "/api/v1/dryer/changeover/decisions")
            self.assertEqual(code_d, 200)
            self.assertEqual(payload_d["count"], 2)
        finally:
            orch.close()

    def test_cli_changeover_subcommand(self) -> None:
        from gypsum_tunnel_align.cli import run_cli

        code, payload = run_cli(["changeover", "--seed", "9909", "--count", "32"])
        self.assertEqual(code, 0)
        assert payload is not None
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["chosen_strategy"], "grade_split_trial")
        self.assertTrue(payload["mixed_batch_invariance_passed"])
        self.assertTrue(payload["live_steam_untouched"])
        self.assertTrue(payload["rollback_reproducible"])


if __name__ == "__main__":
    unittest.main()
