#!/usr/bin/env python3
"""Small filesystem-only regression checks for stage completion and resume."""
from __future__ import annotations

import json
import csv
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from contextlib import ExitStack
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_sequence_wp1_wp2 as runner


class StageStateTests(unittest.TestCase):
    @staticmethod
    def full_audit() -> dict:
        methods = {name: {"queries": 22, "poses_returned": 22, "return_rate": 1.0,
                          "exhaustive_pairs_validated": 10098}
                   for name in ("WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID")}
        return {"status": "passed", "query_count": 22, "methods": methods,
            "all_queries_exhaustively_paired_to_every_registered_reference": True,
            "registered_reference_count": 459, "selected_reference_count": 476,
            "map_points3D": 9417, "registered_query_overlap": 0,
            "gt_accuracy_and_recall": "withheld; camera frame unresolved"}

    def test_valid_legacy_full_protocol_audit(self):
        self.assertEqual(runner._validate_reuse_audit(self.full_audit(), 22), "legacy_full_protocol")

    def test_valid_modern_full_protocol_audit(self):
        audit = self.full_audit()
        audit["audit_scope"] = "full_protocol"
        audit["map_pair_generation"] = {"strategy": "exhaustive", "final_unique_pairs": 112812}
        audit["map_statistics"] = {"registered_reference_images": 459, "points3D": 9417}
        self.assertEqual(runner._validate_reuse_audit(audit, 22), "full_protocol")

    def test_legacy_baseline_full_audit_with_regenerated_scoped_statistics_is_reusable(self):
        """Legacy flat values remain auditable after modern scoped fields are added."""
        audit = self.full_audit()
        audit.update({
            "audit_scope": "full_protocol",
            "map_pair_generation": {"strategy": "exhaustive", "final_unique_pairs": 112812},
            "map_statistics": {"input_reference_images": 476,
                "registered_reference_images": 459, "points3D": 9417},
        })
        self.assertEqual(runner._validate_reuse_audit(audit, 22), "full_protocol")

    def test_modern_full_protocol_audit_rejects_missing_scoped_map_statistics(self):
        audit = self.full_audit()
        audit.update({"audit_scope": "full_protocol",
                      "map_pair_generation": {"strategy": "exhaustive", "final_unique_pairs": 112812}})
        with self.assertRaisesRegex(RuntimeError, "scoped pair-generation or map-statistics"):
            runner._validate_reuse_audit(audit, 22)

    def test_modern_full_protocol_audit_rejects_incomplete_scoped_map_statistics(self):
        audit = self.full_audit()
        audit.update({"audit_scope": "full_protocol",
                      "map_pair_generation": {"strategy": "exhaustive", "final_unique_pairs": 112812},
                      "map_statistics": {"registered_reference_images": 459}})
        with self.assertRaisesRegex(RuntimeError, "valid map statistics"):
            runner._validate_reuse_audit(audit, 22)

    def test_valid_prepare_split_audit(self):
        audit = {"status": "passed", "audit_scope": "prepare_split", "query_count": 22,
            "reference_count": 476, "query_timestamps_us": list(range(22)),
            "query_selection_sha256": "q", "reference_selection_sha256": "r",
            "camera_calibration": "verified", "map_stage_started": False}
        self.assertEqual(runner._validate_reuse_audit(audit, 22), "prepare_split")

    def test_legacy_audit_missing_method_rejected(self):
        audit = self.full_audit()
        del audit["methods"]["WP2_count"]
        with self.assertRaisesRegex(RuntimeError, "method set"):
            runner._validate_reuse_audit(audit, 22)

    def test_legacy_audit_failed_return_rate_rejected(self):
        audit = self.full_audit()
        audit["methods"]["WP2_count"]["return_rate"] = 0.95
        with self.assertRaisesRegex(RuntimeError, "incomplete localization"):
            runner._validate_reuse_audit(audit, 22)

    def test_legacy_audit_wrong_query_count_rejected(self):
        audit = self.full_audit()
        audit["query_count"] = 12
        with self.assertRaisesRegex(RuntimeError, "query count"):
            runner._validate_reuse_audit(audit, 22)

    def test_reusable_feature_prefers_source_audit_over_missing_override(self):
        with tempfile.TemporaryDirectory(prefix="feature-audit-path-test-") as tmp:
            source_run = Path(tmp) / "matched_v1"
            source_run.mkdir()
            (source_run / "protocol_validation.json").write_text("{}")
            override = Path(tmp) / "hybrid_auto_v1/source_baseline_protocol_validation.json"
            self.assertEqual(runner._reusable_feature_audit_path(source_run, override),
                             source_run / "protocol_validation.json")

    def test_reusable_feature_uses_existing_override_only_if_source_audit_absent(self):
        with tempfile.TemporaryDirectory(prefix="feature-audit-path-test-") as tmp:
            source_run = Path(tmp) / "matched_v1"
            source_run.mkdir()
            override = Path(tmp) / "copied_audit.json"
            override.write_text("{}")
            self.assertEqual(runner._reusable_feature_audit_path(source_run, override), override)

    def test_reusable_feature_rejects_missing_source_and_override_audits(self):
        with tempfile.TemporaryDirectory(prefix="feature-audit-path-test-") as tmp:
            source_run = Path(tmp) / "matched_v1"
            source_run.mkdir()
            with self.assertRaisesRegex(RuntimeError, "no protocol audit"):
                runner._reusable_feature_audit_path(source_run, Path(tmp) / "missing.json")

    def _subject03_reuse_fixture(self, root: Path, *, feature=True, group_count=667,
                                  audit=None, wrong_identity=False, wrong_split=False):
        source_run = root / "matched_v1"
        map_dir = source_run / "map"
        (source_run / "stage_state").mkdir(parents=True)
        map_dir.mkdir()
        source = map_dir / "map_superpoint.h5"
        names = [f"frame_{i:010d}.png" for i in range(667)]
        if feature:
            import h5py
            import numpy as np
            with h5py.File(source, "w") as h5:
                for name in names[:group_count]:
                    group = h5.create_group(name)
                    group.create_dataset("keypoints", data=np.array([[1.0, 2.0]], dtype=np.float32))
                    group.create_dataset("descriptors", data=np.ones((256, 1), dtype=np.float32))
                    group.create_dataset("scores", data=np.ones(1, dtype=np.float32))
                    group.create_dataset("image_size", data=np.array([640, 480], dtype=np.int32))
            os.utime(source, (1735689600, 1735689600))
        config = {"sequence": "03_rocket_earth_dark",
            "data_root": "/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/sequences/03_rocket_earth_dark",
            "output_root": str(source_run), "query_count": 22, "map_stride": 5,
            "event_window_ms": 10, "time_surface_tau_ms": 5, "ransac_threshold_px": 12,
            "camera_calibration_zip": "/home/fabio/VAMR-mini-project/data/official_calibration/00_calib_results.zip",
            "camera_calibration_sha256": "6a62a8aec40e4f333f1230e5995b14d6f280872af11e3f630b0a97fa627336df",
            "map_min_registered_images": 30, "pair_generation": "exhaustive"}
        metadata = {"sequence": "03_rocket_earth_dark", "config": config,
            "config_sha256": runner.SUBJECT_03_LEGACY_FEATURE_CONFIG_SHA256,
            "created_utc": "2000-01-01T00:00:00Z",
            "software": {"runner_sha256": runner.SUBJECT_03_LEGACY_FEATURE_RUNNER_SHA256,
                         "hloc_revision": "test-revision"}}
        if wrong_identity:
            metadata["sequence"] = "02_rocket_earth_light"
        (source_run / "run_metadata.json").write_text(json.dumps(metadata))
        state = {"stage": "map", "config_sha256": metadata["config_sha256"],
                 "completed_utc": "2100-01-01T00:00:00Z", "outputs": []}
        (source_run / "stage_state/map.json").write_text(json.dumps(state))
        with (source_run / "reference_selection.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["image"])
            writer.writeheader()
            writer.writerows({"image": n} for n in names)
        (source_run / "map/map_pairs.txt").write_text("")
        audit_path = root / "report/protocol_validation.json"
        audit_path.parent.mkdir()
        report = self.full_audit()
        report.update({"selected_reference_count": 667, "registered_reference_count": 651,
                       "map_points3D": 5776})
        if wrong_split:
            report["selected_reference_count"] = 666
        if audit is not None:
            report = audit
        audit_path.write_text(json.dumps(report))
        prepared = {"sequence": "03_rocket_earth_dark",
                    "query_windows": [{"query": f"query_{i}", "frame": i} for i in range(22)]}
        return source_run, source, names, prepared, audit_path

    def _validate_subject03_fixture(self, root: Path, **kwargs):
        source_run, source, names, prepared, audit_path = self._subject03_reuse_fixture(root, **kwargs)
        with mock.patch.object(runner, "SUBJECT_03_LEGACY_FEATURE_BASELINE", source_run), \
             mock.patch.object(runner, "SUBJECT_03_LEGACY_FEATURE_AUDIT", audit_path), \
             mock.patch.object(runner, "_validate_stage_record"), \
             mock.patch.object(runner, "_validate_reusable_map_inputs"):
            return runner._validate_reusable_superpoint_source(source, names, prepared,
                "test-revision", audit_path)

    def test_subject03_legacy_feature_manifest_omission_accepted(self):
        with tempfile.TemporaryDirectory(prefix="subject03-legacy-feature-test-") as tmp:
            result = self._validate_subject03_fixture(Path(tmp))
            self.assertEqual(result["source_manifest_status"], "known_legacy_manifest_omission")
            self.assertEqual(result["feature_group_count"], 667)

    def test_subject03_legacy_feature_missing_or_incomplete_rejected(self):
        for options in ({"feature": False}, {"group_count": 666}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises((RuntimeError, OSError)):
                    self._validate_subject03_fixture(Path(tmp), **options)

    def test_subject03_prepare_only_audit_rejected(self):
        prepare_audit = {"status": "passed", "audit_scope": "prepare_split", "query_count": 22,
            "reference_count": 667, "query_timestamps_us": list(range(22)),
            "query_selection_sha256": "q", "reference_selection_sha256": "r",
            "camera_calibration": "verified", "map_stage_started": False}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "full-protocol audit"):
                self._validate_subject03_fixture(Path(tmp), audit=prepare_audit)

    def test_subject03_wrong_identity_or_reference_split_rejected(self):
        for options in ({"wrong_identity": True}, {"wrong_split": True}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(RuntimeError):
                    self._validate_subject03_fixture(Path(tmp), **options)

    def test_subject03_audit_path_is_pinned_to_full_protocol_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            source_run = Path(tmp) / "matched_v1"
            source_run.mkdir()
            source_audit = source_run / "protocol_validation.json"
            source_audit.write_text(json.dumps({"status": "passed", "audit_scope": "prepare_split"}))
            override = Path(tmp) / "hybrid/source_audit.json"
            override.parent.mkdir()
            override.write_text("{}")
            with mock.patch.object(runner, "SUBJECT_03_LEGACY_FEATURE_BASELINE", source_run), \
                 mock.patch.object(runner, "SUBJECT_03_LEGACY_FEATURE_AUDIT", override):
                self.assertEqual(runner._reusable_feature_audit_path(source_run, source_audit), override)

    def test_subject03_config_points_to_baseline_full_protocol_audit(self):
        config_path = (Path(__file__).resolve().parents[3]
            / "configs/dataset_evaluation/03_rocket_earth_dark_hybrid_auto_v1.json")
        config = json.loads(config_path.read_text())
        expected = "/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/runs/03_rocket_earth_dark/matched_v1/report/protocol_validation.json"
        self.assertEqual(config["reuse_prepared_audit_output"], expected)
        self.assertEqual(runner._reusable_feature_audit_path(
            runner.SUBJECT_03_LEGACY_FEATURE_BASELINE,
            Path(config["reuse_prepared_audit_output"])),
            runner.SUBJECT_03_LEGACY_FEATURE_AUDIT)

    def test_prepare_only_override_never_selected_as_feature_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            source_run = Path(tmp) / "baseline"
            source_run.mkdir()
            override = Path(tmp) / "prepare_only.json"
            override.write_text(json.dumps({"status": "passed", "audit_scope": "prepare_split"}))
            with self.assertRaisesRegex(RuntimeError, "full-protocol"):
                runner._reusable_feature_audit_path(source_run, override)

    def test_stage_requires_intact_outputs(self):
        with tempfile.TemporaryDirectory(prefix="stage-state-test-") as tmp:
            out = Path(tmp)
            artifact = out / "artifact.txt"
            artifact.write_text("valid")
            runner._mark_stage(out, "prepare", "fingerprint", [artifact])
            self.assertTrue(runner._stage_done(out, "prepare", "fingerprint"))
            artifact.write_text("changed")
            self.assertFalse(runner._stage_done(out, "prepare", "fingerprint"))

    def _recover_existing_map_with_optional_pair_metadata(self, present_optional,
                                                         missing_mandatory=None,
                                                         config=None):
        with tempfile.TemporaryDirectory(prefix="map-recovery-manifest-test-") as tmp:
            root = Path(tmp)
            out = root / "matched_v1"
            map_dir = out / "map"
            reconstruction_dir = map_dir / "reconstruction"
            reconstruction_dir.mkdir(parents=True)
            for relative in (
                    "map/map_superpoint.h5", "map/map_pairs.txt",
                    "map/map_matches_lightglue.h5", "map/reconstruction/database.db",
                    "map/reconstruction/cameras.bin", "map/reconstruction/images.bin",
                    "map/reconstruction/points3D.bin", "map/map_statistics.json",
                    "frame_alignment_hypotheses.json"):
                if relative == missing_mandatory:
                    continue
                path = out / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"existing validated artifact\n")
            if config and config.get("pair_generation") == "hybrid":
                (map_dir / "map_netvlad.h5").write_bytes(b"validated netvlad fixture\n")
            for name in present_optional:
                (map_dir / name).write_text('{"legacy_fixture": true}\n')
            with (out / "reference_selection.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["image"])
                writer.writeheader()
                writer.writerow({"image": "reference.png"})
            (out / "prepared_sequence.json").write_text(json.dumps(
                {"query_windows": [{"query": "query.png"}]}))
            (out / "camera_calibration_resolved.json").write_text("{}")

            reconstruction = SimpleNamespace(
                images={1: SimpleNamespace(name="reference.png")}, num_points3D=lambda: 1)
            expensive = (
                (runner.extract_features, "main"),
                (runner.pairs_from_exhaustive, "main"),
                (runner, "generate_pairs"),
                (runner.match_features, "main"),
                (runner.reconstruction, "create_empty_db"),
                (runner.reconstruction, "import_images"),
                (runner.reconstruction, "import_features"),
                (runner.reconstruction, "import_matches"),
                (runner.reconstruction, "estimation_and_geometric_verification"),
                (runner.reconstruction, "run_reconstruction"),
            )
            with ExitStack() as stack:
                stack.enter_context(mock.patch.object(runner, "_stage_done",
                    side_effect=lambda _out, stage, _fp: stage == "prepare"))
                validate_inputs = stack.enter_context(mock.patch.object(
                    runner, "_validate_reusable_map_inputs",
                    return_value={"map_pair_count": 1}))
                stack.enter_context(mock.patch.object(runner.pycolmap, "Reconstruction",
                                                     return_value=reconstruction))
                expensive_mocks = [stack.enter_context(mock.patch.object(owner, attr))
                                   for owner, attr in expensive]

                runner._build_map(config or {"map_min_registered_images": 1}, root, out,
                                  "test-fingerprint")

            validate_inputs.assert_called_once()
            for call in expensive_mocks:
                call.assert_not_called()
            manifest = json.loads((out / "stage_state/map.json").read_text())
            recorded = {item["path"] for item in manifest["outputs"]}
            mandatory = {
                "map/map_superpoint.h5", "map/map_pairs.txt", "map/map_matches_lightglue.h5",
                "map/reconstruction/cameras.bin", "map/reconstruction/images.bin",
                "map/reconstruction/points3D.bin", "map/reconstruction/database.db",
                "map/registered_reference_images.txt", "map/map_statistics.json",
                "frame_alignment_hypotheses.json",
            }
            expected_optional = {f"map/{name}" for name in present_optional}
            if config and config.get("pair_generation") == "hybrid":
                expected_optional.add("map/map_netvlad.h5")
            self.assertTrue(mandatory <= recorded)
            self.assertEqual(recorded - mandatory, expected_optional)
            self.assertTrue(runner._stage_done(out, "map", "test-fingerprint"))

    def test_map_recovery_manifest_keeps_both_optional_pair_files(self):
        self._recover_existing_map_with_optional_pair_metadata(
            {"pair_generation_metadata.json", "pair_generation_statistics.json"})

    def test_map_recovery_manifest_allows_missing_metadata(self):
        self._recover_existing_map_with_optional_pair_metadata({"pair_generation_statistics.json"})

    def test_map_recovery_manifest_allows_missing_statistics(self):
        self._recover_existing_map_with_optional_pair_metadata({"pair_generation_metadata.json"})

    def test_map_recovery_manifest_allows_both_optional_pair_files_missing(self):
        self._recover_existing_map_with_optional_pair_metadata(set())

    def test_subject00_hybrid_auto_recovery_does_not_require_fresh_feature_reuse_record(self):
        config_path = (Path(__file__).resolve().parents[3]
            / "configs/dataset_evaluation/00_peanuts_dark_hybrid_auto_v2.json")
        config = json.loads(config_path.read_text())
        self.assertFalse(config.get("reuse_superpoint_features_from"))
        self.assertEqual(runner._hybrid_map_additional_outputs(config, Path("/run/map")),
                         [Path("/run/map/map_netvlad.h5")])
        recovery_config = dict(config)
        recovery_config.pop("initial_pair_strategy")
        recovery_config["map_min_registered_images"] = 1
        self._recover_existing_map_with_optional_pair_metadata(set(), config=recovery_config)

    def test_hybrid_reuse_branch_still_requires_superpoint_validation_evidence(self):
        config = {"pair_generation": "hybrid",
                  "reuse_superpoint_features_from": "/baseline/map/map_superpoint.h5"}
        with tempfile.TemporaryDirectory(prefix="hybrid-reuse-manifest-test-") as tmp:
            out = Path(tmp)
            (out / "map").mkdir()
            (out / "map/map_netvlad.h5").write_text("present")
            output_paths = runner._hybrid_map_additional_outputs(config, out / "map")
            self.assertEqual(output_paths, [out / "map/map_netvlad.h5",
                                            out / "map/superpoint_reuse_validation.json"])
            with self.assertRaisesRegex(FileNotFoundError, "superpoint_reuse_validation.json"):
                runner._mark_stage(out, "map", "fp", output_paths)

    def _subject00_interrupted_run_fixture(self, out: Path):
        config_path = (Path(__file__).resolve().parents[3]
            / "configs/dataset_evaluation/00_peanuts_dark_hybrid_auto_v2.json")
        config = json.loads(config_path.read_text())
        config["output_root"] = str(out)
        old_metadata = {"sequence": config["sequence"], "config": config,
            "config_sha256": runner.SUBJECT_00_AUTO_MAP_MANIFEST_OLD_FINGERPRINT,
            "software": {"runner_sha256": runner.SUBJECT_00_AUTO_MAP_MANIFEST_OLD_RUNNER_SHA256,
                         "hloc_revision": "test-hloc"}}
        (out / "run_metadata.json").write_text(json.dumps(old_metadata))
        (out / "stage_state").mkdir(parents=True)
        (out / "map").mkdir()
        for name in ("prepared_sequence.json", "query_selection.csv", "reference_selection.csv",
                     "camera_calibration_resolved.json"):
            (out / name).write_text("fixture\n")
        prepared = {"config_sha256": runner.SUBJECT_00_AUTO_MAP_MANIFEST_OLD_FINGERPRINT}
        (out / "prepared_sequence.json").write_text(json.dumps(prepared))
        state = {"stage": "prepare", "config_sha256": runner.SUBJECT_00_AUTO_MAP_MANIFEST_OLD_FINGERPRINT,
                 "completed_utc": "2026-12-12T07:35:15Z", "details": {"fixture": True},
                 "outputs": [{"path": name, "size_bytes": (out / name).stat().st_size}
                             for name in ("prepared_sequence.json", "query_selection.csv",
                                          "reference_selection.csv", "camera_calibration_resolved.json")]}
        (out / "stage_state/prepare.json").write_text(json.dumps(state))
        return config, old_metadata

    def test_subject00_map_manifest_compatibility_migration_is_exact_and_validated(self):
        with tempfile.TemporaryDirectory(prefix="subject00-map-manifest-migration-") as tmp:
            out = Path(tmp) / "hybrid_auto_v2"
            out.mkdir()
            config, old_metadata = self._subject00_interrupted_run_fixture(out)
            with mock.patch.object(runner, "SUBJECT_00_AUTO_MAP_MANIFEST_RUN", out), \
                 mock.patch.object(runner.subprocess, "run",
                                   return_value=SimpleNamespace(stdout="test-hloc")), \
                 mock.patch.object(runner, "_validate_stage_record") as validate_prepare, \
                 mock.patch.object(runner, "_validate_subject00_prepared_reuse") as validate_split, \
                 mock.patch.object(runner, "_validate_interrupted_hybrid_auto_map",
                                   return_value={"registered_reference_count": 207}) as validate_map:
                migrated = runner._migrate_subject00_auto_map_manifest_failure(
                    out, config, "new-fingerprint", old_metadata)
            self.assertTrue(migrated)
            validate_prepare.assert_called_once_with(out, "prepare",
                runner.SUBJECT_00_AUTO_MAP_MANIFEST_OLD_FINGERPRINT)
            validate_split.assert_called_once()
            validate_map.assert_called_once()
            self.assertEqual(json.loads((out / "run_metadata.json").read_text())["config_sha256"],
                             "new-fingerprint")
            self.assertTrue((out / "run_metadata_pre_map_manifest_recovery.json").is_file())
            self.assertTrue((out / "prepared_sequence_pre_map_manifest_recovery.json").is_file())
            self.assertEqual(json.loads((out / "stage_state/prepare.json").read_text())[
                "config_sha256"], "new-fingerprint")
            self.assertFalse((out / "stage_state/map.json").exists())

    def test_subject00_map_manifest_migration_does_not_advance_on_failed_artifact_validation(self):
        with tempfile.TemporaryDirectory(prefix="subject00-map-manifest-reject-") as tmp:
            out = Path(tmp) / "hybrid_auto_v2"
            out.mkdir()
            config, old_metadata = self._subject00_interrupted_run_fixture(out)
            before = (out / "run_metadata.json").read_bytes()
            with mock.patch.object(runner, "SUBJECT_00_AUTO_MAP_MANIFEST_RUN", out), \
                 mock.patch.object(runner.subprocess, "run",
                                   return_value=SimpleNamespace(stdout="test-hloc")), \
                 mock.patch.object(runner, "_validate_stage_record"), \
                 mock.patch.object(runner, "_validate_subject00_prepared_reuse"), \
                 mock.patch.object(runner, "_validate_interrupted_hybrid_auto_map",
                                   side_effect=RuntimeError("invalid saved matches")):
                with self.assertRaisesRegex(RuntimeError, "invalid saved matches"):
                    runner._migrate_subject00_auto_map_manifest_failure(
                        out, config, "new-fingerprint", old_metadata)
            self.assertEqual((out / "run_metadata.json").read_bytes(), before)
            self.assertFalse((out / "run_metadata_pre_map_manifest_recovery.json").exists())

    def test_subject04_finalize_compatibility_migration_preserves_validated_stage_artifacts(self):
        with tempfile.TemporaryDirectory(prefix="subject04-finalize-compat-") as tmp:
            out = Path(tmp) / "matched_v1"
            out.mkdir()
            config = {"sequence": "04_floor_loop", "output_root": str(out)}
            old_metadata = {"sequence": "04_floor_loop", "config": config,
                "config_sha256": "old-fingerprint",
                "software": {"runner_sha256": "old-runner", "hloc_revision": "old-hloc"}}
            (out / "run_metadata.json").write_text(json.dumps(old_metadata))
            (out / "prepared_sequence.json").write_text(json.dumps({"config_sha256": "old-fingerprint"}))
            artifact = out / "saved_result.csv"
            artifact.write_text("preserve this saved result\n")
            state = {"stage": "prepare", "config_sha256": "old-fingerprint",
                     "completed_utc": "2026-12-11T00:00:00Z", "details": {"fixture": True},
                     "outputs": [{"path": "saved_result.csv", "size_bytes": artifact.stat().st_size}]}
            (out / "stage_state").mkdir()
            (out / "stage_state/prepare.json").write_text(json.dumps(state))
            inspect_result = {"old_fingerprint": "old-fingerprint", "stage_states": {"prepare": state},
                              "prepared": {"config_sha256": "old-fingerprint"},
                              "map_inputs": {"reconstruction_reused": True}}
            with mock.patch.object(runner, "SUBJECT_04_FINALIZE_COMPAT_RUN", out), \
                 mock.patch.object(runner, "_inspect_subject04_finalize_compatibility",
                                   return_value=inspect_result):
                migrated = runner._migrate_subject04_finalize_compatibility(
                    out, config, "new-fingerprint", old_metadata)
            self.assertTrue(migrated)
            self.assertEqual(artifact.read_text(), "preserve this saved result\n")
            self.assertEqual(json.loads((out / "prepared_sequence.json").read_text())["config_sha256"],
                             "new-fingerprint")
            self.assertEqual(json.loads((out / "stage_state/prepare.json").read_text())[
                "config_sha256"], "new-fingerprint")
            self.assertEqual(json.loads((out / "run_metadata.json").read_text())["config_sha256"],
                             "new-fingerprint")
            self.assertTrue((out / "compatibility_backup/subject04_pre_finalize_runner_update/run_metadata.json").is_file())

    def test_map_recovery_manifest_still_requires_mandatory_inputs(self):
        with self.assertRaisesRegex(FileNotFoundError, "map_matches_lightglue.h5"):
            self._recover_existing_map_with_optional_pair_metadata(
                set(), missing_mandatory="map/map_matches_lightglue.h5")

    def test_subject04_recovery_identity_migration_is_exact_and_revalidates_inputs(self):
        with tempfile.TemporaryDirectory(prefix="subject04-runner-migration-test-") as tmp:
            out = Path(tmp) / "matched_v1"
            (out / "stage_state").mkdir(parents=True)
            config = {"sequence": "04_floor_loop", "output_root": str(out)}
            old_fingerprint = "previous-config-fingerprint"
            old_runner = runner.SUBJECT_04_PRE_PAIR_METADATA_FIX_RUNNER_SHA256
            old_metadata = {"sequence": "04_floor_loop", "config": config,
                "config_sha256": old_fingerprint,
                "software": {"runner_sha256": old_runner, "hloc_revision": "test-hloc"}}
            (out / "run_metadata.json").write_text(json.dumps(old_metadata))
            (out / "stage_state/prepare.json").write_text(json.dumps({
                "stage": "prepare", "config_sha256": old_fingerprint,
                "outputs": [{"path": "prepared_sequence.json"}]}))
            (out / "prepared_sequence.json").write_text(json.dumps({"query_windows": []}))
            (out / "runner_compatibility_migration.json").write_text(json.dumps({
                "status": "validated_and_migrated", "sequence": "04_floor_loop",
                "reason": "known pre-fix reference-only GT alignment diagnostic failure",
                "old_runner_sha256": runner.ALIGNMENT_FAILURE_RUNNER_SHA256,
                "new_runner_sha256": old_runner,
                "new_config_sha256": old_fingerprint}))
            (out / "status.json").write_text(json.dumps({
                "state": "failed", "current_stage": "map", "exit_code": 1}))
            (out / "execution.log").write_text(
                "Reference camera centers are nearly collinear; frame alignment is ambiguous")

            with mock.patch.object(runner, "SUBJECT_04_ALIGNMENT_MIGRATION_RUN", out), \
                 mock.patch.object(runner.subprocess, "run",
                                   return_value=SimpleNamespace(stdout="test-hloc")), \
                 mock.patch.object(runner, "_validate_stage_record") as validate_prepare, \
                 mock.patch.object(runner, "_validate_reusable_map_inputs",
                                   return_value={"map_pair_count": 1461195}) as validate_map:
                migrated = runner._migrate_subject04_pair_metadata_recovery(
                    out, config, "new-config-fingerprint", old_metadata)

            self.assertTrue(migrated)
            validate_prepare.assert_called_once_with(out, "prepare", old_fingerprint)
            validate_map.assert_called_once()
            current = json.loads((out / "run_metadata.json").read_text())
            prepare = json.loads((out / "stage_state/prepare.json").read_text())
            self.assertEqual(current["config_sha256"], "new-config-fingerprint")
            self.assertEqual(current["software"]["runner_sha256"],
                             runner._sha256(Path(runner.__file__).resolve()))
            self.assertEqual(prepare["config_sha256"], "new-config-fingerprint")
            record = json.loads((out / "runner_compatibility_migration_pair_metadata.json").read_text())
            self.assertFalse(record["map_stage_started"])

    def test_malformed_stage_cannot_be_completed(self):
        with tempfile.TemporaryDirectory(prefix="stage-state-test-") as tmp:
            out = Path(tmp)
            artifact = out / "artifact.txt"
            artifact.write_text("valid")
            path = out / "stage_state/prepare.json"
            path.parent.mkdir()
            path.write_text(json.dumps({"config_sha256": "fingerprint", "outputs": [
                {"path": "artifact.txt", "size_bytes": 5}]}))
            self.assertFalse(runner._stage_done(out, "prepare", "fingerprint"))

    def test_finalize_rejects_missing_stages_without_marking_success(self):
        with tempfile.TemporaryDirectory(prefix="stage-state-test-") as tmp:
            out = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "incomplete hybrid run"):
                runner._finalize_hybrid({"pair_generation": "hybrid"}, out, "fingerprint")
            self.assertFalse((out / "stage_state/finalize.json").exists())

    def test_all_stage_runs_gt_evaluate_after_localization_before_finalize(self):
        config = {"schema_version": 1, "sequence": "test", "data_root": "/tmp",
                  "output_root": "/tmp", "camera_calibration_zip": "/tmp/missing-calibration"}
        with mock.patch.object(runner, "_load_config", return_value=(config, Path("/tmp"), Path("/tmp"), "fp")), \
             mock.patch.object(runner, "_initialize_run"), \
             mock.patch.object(runner, "_prepare"), \
             mock.patch.object(runner, "_build_map"), \
             mock.patch.object(runner, "_stage_done", return_value=True), \
             mock.patch.object(runner, "_representations"), \
             mock.patch.object(runner, "_localize_all"), \
             mock.patch.object(runner, "_finalize_hybrid") as finalize, \
             mock.patch.object(runner, "_evaluate") as evaluate, \
             mock.patch("sys.argv", ["runner", "--config", "unused.json", "--stage", "all"]):
            runner.main()
            evaluate.assert_called_once()
            finalize.assert_called_once()


if __name__ == "__main__":
    unittest.main()
