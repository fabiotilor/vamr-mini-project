#!/usr/bin/env python3
"""Filesystem-only recovery and planning tests for the hybrid suite runner."""
from __future__ import annotations

import json
import argparse
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_hybrid_dataset_suite as suite


class HybridSuiteTests(unittest.TestCase):
    def test_manifest_only_classifies_requested_sequences(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            requested = ("00_peanuts_dark", "04_floor_loop")

            def classify(sequence, dataset_root, runs_root, archive_root):
                return {"sequence": sequence, "classification": "blocked_by_technical_issue",
                        "reason": "test fixture"}

            with mock.patch.object(suite, "classify_sequence", side_effect=classify) as classify_mock:
                manifest = suite.build_manifest(root, root, requested)

            self.assertEqual([row["sequence"] for row in manifest["sequences"]], list(requested))
            self.assertEqual(manifest["sequence_count"], len(requested))
            self.assertEqual(classify_mock.call_count, len(requested))

    def test_readiness_classification_uses_artifacts_not_config_presence(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, archive = Path(tmp) / "seq", Path(tmp) / "seq.tgz"
            archive.write_bytes(b"archive")
            baseline = {"ready": False, "reason": "missing 22-query baseline"}
            result = suite.classify_from_evidence("03_rocket_earth_dark", None, baseline,
                True, False, True, data, archive)
            self.assertEqual(result["classification"], "needs_exhaustive_baseline_or_preparation")
            self.assertEqual(result["action"], "prepare_baseline_then_hybrid")
            result = suite.classify_from_evidence("03_rocket_earth_dark", None,
                {"ready": True, "reason": "passed"}, True, True, True, data, archive)
            self.assertEqual(result["classification"], "ready_for_hybrid_evaluation")

    def test_valid_completed_hybrid_is_skipped(self):
        result = suite.classify_from_evidence("02_rocket_earth_light",
            {"path": "/DATA/hybrid_auto_v2"}, {}, True, True, True, Path("/d"), Path("/a"))
        self.assertEqual(result["classification"], "already_completed_and_valid")
        self.assertEqual(result["action"], "skip")

    def test_resume_uses_only_validated_stage_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "stage_state").mkdir()
            artifact = root / "map.bin"
            artifact.write_bytes(b"map")
            suite.atomic_json(root / "stage_state/map.json", {"stage": "map", "config_sha256": "fp",
                "outputs": [{"path": "map.bin", "size_bytes": 3}]})
            self.assertTrue(suite.stage_marker_valid(root, "map", "fp"))
            artifact.write_bytes(b"broken")
            self.assertFalse(suite.stage_marker_valid(root, "map", "fp"))

    def test_invalid_or_incomplete_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "stage_state").mkdir()
            suite.atomic_json(root / "stage_state/prepare.json", {"stage": "prepare",
                "config_sha256": "other", "outputs": []})
            self.assertFalse(suite.outputs_valid(root, "fp")[0])

    def test_completed_hybrid_requires_every_intact_manifest_and_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs/02_rocket_earth_light/hybrid_auto_v1"
            (root / "stage_state").mkdir(parents=True)
            for stage in suite.REQUIRED_STAGE_MARKERS:
                artifact = root / f"artifacts/{stage}.bin"
                artifact.parent.mkdir(exist_ok=True)
                artifact.write_bytes(stage.encode())
                suite.atomic_json(root / "stage_state" / f"{stage}.json", {
                    "stage": stage, "config_sha256": "fp",
                    "outputs": [{"path": str(artifact.relative_to(root)),
                                 "size_bytes": artifact.stat().st_size}]})
            suite.atomic_json(root / "run_metadata.json", {"config_sha256": "fp", "config": {
                "sequence": "02_rocket_earth_light", "pair_generation": "hybrid",
                "initial_pair_strategy": "automatic_verified_geometry", "query_count": 22}})
            suite.atomic_json(root / "protocol_validation.json", {"status": "passed",
                "sequence": "02_rocket_earth_light", "query_count": 22,
                "registered_reference_count": 120,
                "gt_accuracy_and_recall": "withheld; frame unresolved"})
            suite.atomic_json(root / "map/hybrid_auto_initialization_audit.json", {"status": "passed"})
            self.assertIsNotNone(suite.completed_hybrid("02_rocket_earth_light", root.parents[1]))
            (root / "artifacts/map.bin").write_bytes(b"corrupt-size")
            self.assertIsNone(suite.completed_hybrid("02_rocket_earth_light", root.parents[1]))

    def test_sequence_failure_does_not_abort_later_sequences(self):
        results = {}
        def attempt(seq):
            if seq == "bad":
                raise RuntimeError("sequence-specific failure")
            return {"status": "completed"}
        for seq in ("bad", "good"):
            results[seq] = suite.attempt_sequence(lambda seq=seq: attempt(seq))
        self.assertEqual(results["bad"]["status"], "failed")
        self.assertEqual(results["good"]["status"], "completed")

    def test_atomic_status_update_is_valid_json_and_leaves_no_temp_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "status.json"
            suite.atomic_json(path, {"state": "running", "count": 2})
            self.assertEqual(json.loads(path.read_text()), {"state": "running", "count": 2})
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])

    def test_suite_lock_rejects_a_concurrent_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "suite.lock"
            owner = suite.lock_suite(lock_path)
            try:
                with self.assertRaisesRegex(RuntimeError, "another hybrid dataset suite"):
                    suite.lock_suite(lock_path)
            finally:
                owner.close()

    def test_output_collision_selects_new_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "03_rocket_earth_dark"
            parent.mkdir()
            for version in (1, 2):
                (parent / f"hybrid_auto_v{version}").mkdir()
            self.assertEqual(suite.select_output_root("03_rocket_earth_dark", Path(tmp)),
                             parent / "hybrid_auto_v3")

    def test_interrupted_matching_run_is_selected_for_safe_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            root = runs / "03_rocket_earth_dark/hybrid_auto_v2"
            root.mkdir(parents=True)
            cfg_path = Path(tmp) / "suite_config.json"
            cfg = {"sequence": "03_rocket_earth_dark", "output_root": str(root.resolve()),
                   "pair_generation": "hybrid"}
            cfg_path.write_text(json.dumps(cfg))
            revision = "test-hloc-rev"
            metadata = {"config": cfg, "config_path": str(cfg_path),
                "config_sha256": suite.recompute_fingerprint(cfg, revision),
                "software": {"runner_sha256": suite.sha256(suite.RUNNER),
                             "hloc_revision": revision}}
            suite.atomic_json(root / "run_metadata.json", metadata)
            self.assertEqual(suite.select_output_root("03_rocket_earth_dark", runs), root)

    def test_hybrid_config_regenerates_unmanifested_features_and_keeps_automatic_init(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "matched_v1"
            (baseline / "stage_state").mkdir(parents=True)
            suite.atomic_json(baseline / "run_metadata.json", {"config": {
                "sequence": "00_peanuts_dark", "output_root": str(baseline),
                "query_count": 22, "map_stride": 5}})
            suite.atomic_json(baseline / "stage_state/map.json", {"outputs": [
                {"path": "map/map_statistics.json", "size_bytes": 1}]})
            cfg = suite.generate_hybrid_config("00_peanuts_dark",
                {"path": str(baseline)}, Path(tmp) / "hybrid_auto_v1",
                Path(tmp) / "protocol_validation.json", Path(tmp))
            self.assertEqual(cfg["pair_generation"], "hybrid")
            self.assertEqual(cfg["initial_pair_strategy"], "automatic_verified_geometry")
            self.assertNotIn("reuse_superpoint_features_from", cfg)
            self.assertEqual(cfg["reuse_prepared_from"], str(baseline.resolve()))

    def test_hybrid_only_config_has_no_exhaustive_baseline_dependency(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = suite.generate_hybrid_config("05_rpg_building", {}, root / "runs/05/hybrid_auto_v1",
                                                Path(), root)
            self.assertEqual(cfg["released_ground_truth_frame"], "rgb_cam0")
            self.assertEqual(cfg["pair_generation"], "hybrid")
            self.assertTrue(cfg["skip_baseline_comparison"])
            self.assertNotIn("comparison_baseline", cfg)
            self.assertNotIn("reuse_prepared_from", cfg)
            self.assertNotIn("reuse_superpoint_features_from", cfg)
            self.assertEqual(set(cfg["isolation_roots"]), {"exhaustive_baseline"})
            isolation = Path(cfg["isolation_roots"]["exhaustive_baseline"])
            self.assertTrue(isolation.is_dir())
            output = Path(cfg["output_root"]).resolve()
            self.assertNotEqual(isolation, output)
            self.assertNotIn(output, isolation.parents)
            self.assertNotIn(isolation, output.parents)

    def test_hybrid_only_accepts_all_sixteen_sequences_without_baseline_discovery(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for sequence in suite.SEQUENCES:
                (root / "sequences" / sequence).mkdir(parents=True)
            (root / "calibration.zip").write_bytes(b"test")
            with mock.patch.object(suite, "CALIBRATION", root / "calibration.zip"), \
                 mock.patch.object(suite, "completed_hybrid",
                                   side_effect=AssertionError("prior hybrid inspected")), \
                 mock.patch.object(suite, "baseline_candidate",
                                   side_effect=AssertionError("baseline inspected")):
                manifest = suite.build_manifest(root, root, suite.SEQUENCES, hybrid_only=True)
                args = suite.parse_args(["--hybrid-only", "--suite-root", str(root / "fresh"),
                    *sum((["--sequence", item] for item in suite.SEQUENCES), [])])
            self.assertEqual(args.sequences, list(suite.SEQUENCES))
            self.assertEqual([row["classification"] for row in manifest["sequences"]],
                             ["ready_for_hybrid_evaluation"] * 16)
            self.assertTrue(all(row["planned_action"]["stages"] == list(suite.STAGES)
                                for row in manifest["sequences"]))
            for sequence in suite.SEQUENCES:
                config = suite.generate_hybrid_config(sequence, {},
                    root / "fresh" / "runs" / sequence / "hybrid_auto_v1", Path(), root)
                self.assertEqual(config["pair_generation"], "hybrid")
                self.assertEqual(config["released_ground_truth_frame"], "rgb_cam0")
                self.assertNotIn("comparison_baseline", config)
                self.assertNotIn("reuse_prepared_from", config)
            self.assertTrue(manifest["hybrid_only"])

    def test_hybrid_only_rejects_existing_suite_root(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "already-there"
            root.mkdir()
            with self.assertRaises(SystemExit):
                suite.parse_args(["--hybrid-only", "--suite-root", str(root)])

    def test_hybrid_only_run_never_calls_exhaustive_functions_and_uses_fresh_config(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            suite_root = root / "fresh-suite"
            args = argparse.Namespace(hybrid_only=True, suite_root=suite_root,
                dataset_root=root / "dataset", gpu_index=0, min_gpu_free_mib=0)
            commands = []
            def fake_read_json(path, default=None):
                if str(path).endswith("run_metadata.json"):
                    return {"config_sha256": "test-fingerprint"}
                if str(path).endswith("absolute_pose_evaluation_v1/status.json"):
                    return {"status": "unavailable", "rejected_queries": 22}
                return default
            with mock.patch.object(suite, "CALIBRATION", root / "calibration.zip"), \
                 mock.patch.object(suite, "STAGES", ("prepare", "map", "representations", "localize", "evaluate", "finalize")), \
                 mock.patch.object(suite, "run_logged", side_effect=lambda command, *a, **k: commands.append(command) or 0), \
                 mock.patch.object(suite, "read_json", side_effect=fake_read_json), \
                 mock.patch.object(suite, "outputs_valid", return_value=(True, [])), \
                 mock.patch.object(suite, "stage_needs_gpu_work", return_value=False), \
                 mock.patch.object(suite, "ensure_baseline", side_effect=AssertionError("baseline run")), \
                 mock.patch.object(suite, "baseline_candidate", side_effect=AssertionError("baseline discovery")), \
                 mock.patch.object(suite, "protocol_audit_valid", side_effect=AssertionError("baseline audit")), \
                 mock.patch.object(suite, "completed_hybrid", side_effect=AssertionError("prior output reuse")):
                result = suite.run_sequence("00_peanuts_dark", {}, args, root / "master.log", {}, root / "status.json")
            self.assertEqual(result["gt_accuracy"]["status"], "unavailable")
            self.assertEqual([Path(command[command.index("--stage") + 1]).name for command in commands],
                             list(suite.STAGES))
            self.assertTrue(all(Path(command[2]) == suite.RUNNER for command in commands))
            config = json.loads(Path(result["config"]).read_text())
            self.assertEqual(config["pair_generation"], "hybrid")
            self.assertEqual(config["released_ground_truth_frame"], "rgb_cam0")
            for field in ("comparison_baseline", "reuse_prepared_from", "reuse_superpoint_features_from"):
                self.assertNotIn(field, config)

    def test_unified_pose_summary_has_all_subjects_and_unavailable_rejection_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            evaluation = root / "runs/04_floor_loop/hybrid_auto_v1/absolute_pose_evaluation_v1"
            evaluation.mkdir(parents=True)
            suite.atomic_json(evaluation / "status.json", {"status": "unavailable",
                "planned_queries": 22, "rejected_queries": 22, "reason": "large GT gap"})
            (evaluation / "method_summary.csv").write_text(
                "sequence,method,planned_queries,valid_evaluated_queries,rejected_queries,evaluation_status\n"
                "04_floor_loop,WP2_count,22,0,22,unavailable\n")
            rows = suite.unified_pose_accuracy_rows(suite.SEQUENCES,
                {"04_floor_loop": {"status": "completed", "run_root": str(evaluation.parent)}})
            self.assertEqual(len(rows), 16 * len(suite.POSE_METHODS))
            row = next(r for r in rows if r["sequence"] == "04_floor_loop" and r["method"] == "WP2_count")
            self.assertEqual(row["evaluation_status"], "unavailable")
            self.assertEqual(row["rejected_queries"], "22")
            not_run = next(r for r in rows if r["sequence"] == "15_apartment_day")
            self.assertEqual(not_run["evaluation_status"], "not_run")
            args = argparse.Namespace(suite_root=root / "fresh")
            csv_path, json_path = suite.write_unified_pose_accuracy(args,
                {"04_floor_loop": {"status": "completed", "run_root": str(evaluation.parent)}})
            self.assertEqual(len(csv_path.read_text().splitlines()), 1 + 16 * len(suite.POSE_METHODS))
            payload = json.loads(json_path.read_text())
            self.assertEqual(len(payload["subjects"]), 16)
            self.assertEqual(payload["released_ground_truth_frame_assumption"], "rgb_cam0")

    def test_hybrid_suite_validation_mode_remains_scoped(self):
        self.assertEqual(suite.VALIDATION_SEQUENCES, suite.SEQUENCES[:5])
        self.assertIn("evaluate", suite.STAGES)

    def test_subject01_legacy_baseline_is_discoverable_without_copy(self):
        baseline = suite.baseline_candidate("01_peanuts_light", Path("/unused/runs"))
        self.assertTrue(baseline["ready"], baseline.get("reason"))
        self.assertTrue(baseline["legacy"])
        self.assertEqual(baseline["query_count"], 22)
        self.assertEqual(baseline["reference_count"], 293)
        self.assertEqual(Path(baseline["path"]), suite.ROOT / "data/01_peanuts_light")

    def test_subject01_hybrid_config_uses_legacy_split_and_data_output(self):
        baseline = suite.baseline_candidate("01_peanuts_light", Path("/unused/runs"))
        output = Path("/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/runs/01_peanuts_light/hybrid_auto_v2")
        cfg = suite.generate_hybrid_config("01_peanuts_light", baseline, output,
            output / "baseline_audit.json", Path("/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1"))
        legacy = suite.ROOT / "data/01_peanuts_light"
        self.assertEqual(Path(cfg["data_root"]), legacy)
        self.assertEqual(Path(cfg["comparison_baseline"]), legacy)
        self.assertEqual(Path(cfg["legacy_query_list"]), legacy / "e2vid_wp2_heldout_22_queries.txt")
        self.assertEqual(Path(cfg["legacy_reference_list"]), legacy / "wp1_rgb_common_map_22query_v3/reference_images.txt")
        self.assertNotIn("reuse_prepared_from", cfg)
        self.assertTrue(Path(cfg["output_root"]).is_relative_to(Path("/media/fabio/DATA")))

    def test_00_01_and_04_outputs_are_versioned_and_do_not_overlap_baselines(self):
        root = suite.ROOT / "configs/dataset_evaluation"
        for name in ("00_peanuts_dark_hybrid_auto_v2.json",
                     "01_peanuts_light_hybrid_auto_v2.json", "04_floor_loop_hybrid_auto_v1.json"):
            cfg = json.loads((root / name).read_text())
            output = Path(cfg["output_root"]).resolve()
            self.assertTrue(output.is_relative_to(Path("/media/fabio/DATA")))
            if output.exists():
                self.assertTrue(output.is_dir())
                saved = json.loads((output / "run_metadata.json").read_text())
                self.assertEqual(Path(saved["config"]["output_root"]).resolve(), output)
            for protected in cfg.get("isolation_roots", {}).values():
                protected = Path(protected).resolve()
                self.assertNotEqual(output, protected)
                self.assertNotIn(output, protected.parents)
                self.assertNotIn(protected, output.parents)
        self.assertFalse((Path("/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/runs/00_peanuts_dark/matched_v2")).exists())

    def test_comparison_suite_preserves_02_03_and_adds_00_01_04(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import compare_hybrid_generalization as comparison
        self.assertEqual(set(comparison.SUITE_ROOTS), {
            "00_peanuts_dark", "01_peanuts_light", "02_rocket_earth_light",
            "03_rocket_earth_dark", "04_floor_loop"})
        self.assertEqual(comparison.SUITE_ROOTS["02_rocket_earth_light"][:2],
                         ("matched_v1", "hybrid_auto_v1"))
        self.assertEqual(comparison.SUITE_ROOTS["03_rocket_earth_dark"][:2],
                         ("matched_v1", "hybrid_auto_v1"))

    def test_gt_accuracy_must_remain_withheld(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.json"
            path.write_text(json.dumps({"status": "passed", "sequence": "s", "query_count": 22,
                "registered_reference_count": 10, "gt_accuracy_and_recall": "computed"}))
            valid, why = suite.protocol_audit_valid(path, "s", 22)
            self.assertFalse(valid)
            self.assertIn("withhold", why)

    def test_gpu_preflight_accepts_memory_above_threshold(self):
        probe = {"cuda_available": True, "gpu_index": 0, "gpu_name": "GTX 1660 SUPER",
                 "free_mib": 3800, "total_mib": 6144}
        self.assertIsNone(suite.gpu_preflight_error("map", probe, 2048))
        self.assertEqual(suite.require_gpu_for_stage("map", 0, 2048,
            probe=lambda _: probe), probe)

    def test_gpu_preflight_rejects_memory_below_threshold_clearly(self):
        probe = {"cuda_available": True, "gpu_index": 0, "gpu_name": "GTX 1660 SUPER",
                 "free_mib": 1700, "total_mib": 6144}
        error = suite.gpu_preflight_error("localize", probe, 2048)
        self.assertIn("localize GPU preflight failed", error)
        self.assertIn("1700 MiB free", error)
        self.assertIn("minimum is 2048 MiB", error)
        self.assertIn("stage was not started", error)
        with self.assertRaisesRegex(suite.GPUStagePreflightError, "CPU fallback is refused"):
            suite.require_gpu_for_stage("localize", 0, 2048, probe=lambda _: probe)

    def test_gpu_preflight_threshold_is_configurable(self):
        probe = {"cuda_available": True, "gpu_index": 0, "gpu_name": "GTX 1660 SUPER",
                 "free_mib": 3000, "total_mib": 6144}
        self.assertIsNone(suite.gpu_preflight_error("map", probe, 2048))
        self.assertIn("minimum is 4096 MiB", suite.gpu_preflight_error("map", probe, 4096))
        self.assertEqual(suite.DEFAULT_MIN_GPU_FREE_MIB, 2048)

    def test_gpu_preflight_rejects_missing_cuda(self):
        error = suite.gpu_preflight_error("representations",
            {"cuda_available": False, "gpu_index": 0}, 2048)
        self.assertIn("CUDA device 0 is unavailable", error)
        self.assertIn("requires CUDA", error)
        self.assertIn("CPU fallback is refused", error)

    def test_gpu_memory_is_rechecked_and_can_change_between_stages(self):
        samples = iter((
            {"cuda_available": True, "gpu_index": 0, "gpu_name": "GTX 1660 SUPER", "free_mib": 3500},
            {"cuda_available": True, "gpu_index": 0, "gpu_name": "GTX 1660 SUPER", "free_mib": 1900},
        ))
        probe = lambda _: next(samples)
        suite.require_gpu_for_stage("map", 0, 2048, probe=probe)
        with self.assertRaisesRegex(suite.GPUStagePreflightError, "representations GPU preflight failed"):
            suite.require_gpu_for_stage("representations", 0, 2048, probe=probe)

    def test_gpu_guard_applies_only_to_stages_with_gpu_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertTrue(suite.stage_needs_gpu_work("map", root))
            self.assertTrue(suite.stage_needs_gpu_work("representations", root))
            self.assertTrue(suite.stage_needs_gpu_work("localize", root))
            self.assertFalse(suite.stage_needs_gpu_work("prepare", root))
            self.assertFalse(suite.stage_needs_gpu_work("finalize", root))

    def test_restart_plan_skips_valid_completion_and_keeps_gt_withheld(self):
        result = suite.classify_from_evidence("03_rocket_earth_dark",
            {"path": "/runs/03/hybrid_auto_v1", "audit": "/runs/03/audit.json"}, {},
            True, True, True, Path("/seq"), Path("/archive"))
        self.assertEqual(result["action"], "skip")
        self.assertEqual(suite.protocol_audit_valid(Path(result["hybrid"]["audit"]),
            "03_rocket_earth_dark", 22)[1], "full-protocol audit missing or not passed")


if __name__ == "__main__":
    unittest.main()
