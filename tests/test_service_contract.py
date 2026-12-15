#!/usr/bin/env python3
"""CPU tests for the offline experiment-service contract samples and verifier."""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "docs" / "samples" / "service-contract"
VERIFIER = ROOT / "scripts" / "verify_service_contract.py"
FIXTURES = ROOT / "tests" / "fixtures" / "service-contract-invalid"
sys.path.insert(0, str(ROOT / "scripts"))

import verify_service_contract as v  # noqa: E402


def load_manifest() -> dict:
    return json.loads((SAMPLES / "manifest.json").read_text(encoding="utf-8"))


def load_cases() -> dict[str, dict]:
    cases = {}
    for path in sorted((SAMPLES / "cases").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        cases[data["case_id"]] = data
    return cases


def set_summary(case: dict, summary: dict) -> None:
    entry = next(e for e in case["manifest"]["files"] if e.get("file_type") == "summary")
    data = v.canonical_json_bytes(summary)
    entry["bytes"] = len(data)
    entry["sha256"] = hashlib.sha256(data).hexdigest()
    entry["content"] = summary


class SampleInventoryTests(unittest.TestCase):
    def setUp(self):
        self.manifest = load_manifest()
        self.cases = load_cases()

    def test_inventory_and_manifest_are_clean(self):
        self.assertEqual(self.manifest["contract"], "experiment-service-v0.1")
        self.assertEqual(len(self.manifest["cases"]), 20)
        self.assertEqual(len(self.cases), 20)
        self.assertEqual(v.verify_manifest(SAMPLES), [])
        ids = [entry["case_id"] for entry in self.manifest["cases"]]
        self.assertEqual(len(ids), len(set(ids)))
        for required in (
            "E1-a1",
            "E1-a2",
            "E2-a1",
            "summary-only",
            "execution-failed",
            "execution-cancelled",
            "artifact-integrity",
            "idempotency",
            "worktree-isolation",
            "precheck-manual-trigger",
            "launch-race",
            "termination-unconfirmed",
            "late-writeback",
            "event-delivery",
            "cancel-retry",
            "budget-attempts",
            "escalation",
            "acceptance-gates",
            "control-surface",
            "feedback-loop",
        ):
            self.assertIn(required, ids)

    def test_gaps_cover_g1_to_g9(self):
        gap_ids = [gap["id"] for gap in self.manifest["gaps"]]
        self.assertEqual(gap_ids, [f"G{i}" for i in range(1, 10)])

    def test_no_raw_jsonl_files_are_committed(self):
        self.assertEqual(list(SAMPLES.rglob("*.jsonl")), [])

    def test_manifest_paths_are_relative(self):
        for entry in self.manifest["cases"]:
            self.assertFalse(Path(entry["path"]).is_absolute())
            self.assertTrue(entry["path"].startswith("cases/"))

    def test_no_local_workspace_absolute_paths_in_case_files(self):
        paths = list(sorted((SAMPLES / "cases").glob("*.json")))
        fixtures = ROOT / "tests" / "fixtures" / "service-contract-invalid"
        if fixtures.is_dir():
            paths.extend(sorted(fixtures.rglob("*.json")))
        for path in paths:
            text = path.read_text(encoding="utf-8", errors="ignore")
            self.assertNotIn("D:\\\\AutoResearch", text)
            self.assertNotIn("C:\\\\Users", text)


class FullSampleVerificationTests(unittest.TestCase):
    def test_all_samples_pass(self):
        report = v.verify_samples(SAMPLES)
        self.assertEqual(report["fatal"], [])
        self.assertEqual(report["manifest_errors"], [])
        self.assertEqual(report["failed"], 0)
        self.assertTrue(report["ok"])
        self.assertEqual(report["passed"], 20)

    def test_cli_exit_code_zero_and_json(self):
        proc = subprocess.run(
            [sys.executable, str(VERIFIER)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertTrue(report["ok"])
        self.assertEqual(report["case_count"], 20)

    def test_cli_exit_code_two_for_missing_directory(self):
        proc = subprocess.run(
            [sys.executable, str(VERIFIER), "--samples", str(ROOT / "docs" / "does-not-exist")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(proc.returncode, 2)
        report = json.loads(proc.stdout)
        self.assertTrue(report["fatal"])


class FixtureCliTests(unittest.TestCase):
    def run_fixture(self, name: str) -> tuple[subprocess.CompletedProcess, dict]:
        proc = subprocess.run(
            [sys.executable, str(VERIFIER), "--samples", str(FIXTURES / name)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return proc, json.loads(proc.stdout)

    def test_unreadable_manifest_exits_two(self):
        proc, report = self.run_fixture("bad-utf8-manifest")
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(report["fatal"])
        self.assertTrue(report["fatal"][0].startswith("manifest unreadable:"))
        self.assertFalse(report["ok"])

    def test_unparseable_manifest_exits_two(self):
        proc, report = self.run_fixture("truncated-manifest")
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(report["fatal"][0].startswith("manifest unparseable:"))

    def test_manifest_not_object_exits_two(self):
        proc, report = self.run_fixture("manifest-not-object")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("manifest must be an object", report["fatal"])
        self.assertIn("manifest must be an object", report["manifest_errors"])

    def test_unreadable_case_exits_two(self):
        proc, report = self.run_fixture("bad-utf8-case")
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(report["fatal"][0].startswith("case unreadable:"))
        self.assertTrue(
            any("case unparseable" in e for e in report["manifest_errors"])
        )
        self.assertEqual(report["failed"], 1)
        self.assertFalse(report["ok"])

    def test_unparseable_case_exits_two(self):
        proc, report = self.run_fixture("truncated-case")
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(report["fatal"][0].startswith("case unparseable:"))
        self.assertEqual(report["failed"], 1)

    def test_missing_case_file_exits_two(self):
        proc, report = self.run_fixture("missing-case-file")
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(report["fatal"][0].startswith("case unreadable:"))
        self.assertIn(
            "case file missing: cases/missing.json", report["manifest_errors"]
        )
        self.assertEqual(report["failed"], 1)

    def test_case_not_object_exits_one(self):
        proc, report = self.run_fixture("case-not-object")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(report["fatal"], [])
        self.assertIn(
            "case must be an object: cases/fixture-case.json",
            report["manifest_errors"],
        )
        self.assertEqual(report["failed"], 1)
        self.assertEqual(report["cases"][0]["errors"], ["case must be an object"])

    def test_gap_asymmetry_exits_one(self):
        proc, report = self.run_fixture("gap-asymmetry")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(report["fatal"], [])
        self.assertIn(
            "gap G1 lists case fixture-case but case does not list the gap",
            report["manifest_errors"],
        )
        self.assertEqual(report["passed"], 1)
        self.assertEqual(report["failed"], 0)
        self.assertFalse(report["ok"])

    def test_unlisted_case_file_exits_one(self):
        proc, report = self.run_fixture("unlisted-case-file")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("unlisted case file: cases/unlisted.json", report["manifest_errors"])
        self.assertEqual(report["passed"], 1)

    def test_case_extra_gap_exits_one(self):
        proc, report = self.run_fixture("case-extra-gap")
        self.assertEqual(proc.returncode, 1)
        self.assertIn(
            "case fixture-case lists gap G2 but gap does not list the case",
            report["manifest_errors"],
        )
        self.assertEqual(
            report["manifest_errors"],
            ["case fixture-case lists gap G2 but gap does not list the case"],
        )
        self.assertEqual(report["passed"], 2)
        self.assertEqual(report["failed"], 0)

    def test_duplicate_gap_ref_fixture_exits_one(self):
        proc, report = self.run_fixture("duplicate-gap-ref")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(
            report["manifest_errors"],
            ["case fixture-case has duplicate contract_gaps entry: G1"],
        )


class AcceptanceCaseTests(unittest.TestCase):
    def setUp(self):
        self.cases = load_cases()

    def test_e1_a1_passes(self):
        case = self.cases["E1-a1"]
        self.assertEqual(v.verify_case(case), [])
        self.assertEqual(v.evaluate_acceptance(case)["verdict"], "pass")

    def test_e1_a2_reports_both_missing_places(self):
        result = v.evaluate_acceptance(self.cases["E1-a2"])
        self.assertEqual(result["verdict"], "fail")
        self.assertEqual(
            result["reasons"],
            ["profile:naive", "scheduler_log:radix:S1-multiturn"],
        )
        self.assertEqual(
            result["missing"],
            ["profile:naive", "scheduler_log:radix:S1-multiturn"],
        )

    def test_e2_a1_rejects_foreign_ownership(self):
        result = v.evaluate_acceptance(self.cases["E2-a1"])
        self.assertEqual(result["verdict"], "fail")
        self.assertEqual(result["missing"], ["profile:naive", "profile:radix"])
        conflicts = [r for r in result["reasons"] if r.startswith("ownership_conflict:")]
        self.assertEqual(len(conflicts), 5)

    def test_e2_a1_with_e1_ownership_would_pass(self):
        case = copy.deepcopy(self.cases["E2-a1"])
        for entry in case["manifest"]["files"]:
            if entry.get("present", True):
                entry["owner"] = {"experiment_id": "E1", "attempt": 2}
                entry["relative_path"] = entry["relative_path"].replace("E2-a1", "E1-a2")
        result = v.evaluate_acceptance(case)
        self.assertEqual(result["verdict"], "pass")

    def test_summary_only_is_not_accepted(self):
        result = v.evaluate_acceptance(self.cases["summary-only"])
        self.assertEqual(result["verdict"], "summary_only")
        self.assertFalse(result["accepted"])
        self.assertIn("summary_only", result["reasons"])

    def test_execution_failed_and_cancelled_never_pass(self):
        for case_id, state in (
            ("execution-failed", "failed"),
            ("execution-cancelled", "cancelled"),
        ):
            case = self.cases[case_id]
            self.assertEqual(v.verify_case(case), [])
            result = v.evaluate_acceptance(case)
            self.assertFalse(result["accepted"])
            self.assertIn(f"execution_state:{state}", result["reasons"])
            # Artifacts are complete, yet the verdict stays fail.
            self.assertEqual(result["missing"], [])

    def test_artifact_integrity_detects_corruption_empty_and_absolute(self):
        result = v.evaluate_acceptance(self.cases["artifact-integrity"])
        self.assertFalse(result["accepted"])
        self.assertIn(
            "digest_mismatch:results/dsh-autoresearch/E8-a1/summary.json",
            result["reasons"],
        )
        self.assertIn(
            "empty_file:results/dsh-autoresearch/E8-a1/radix/client.jsonl",
            result["reasons"],
        )
        self.assertIn(
            "non_relative_path:/var/tmp/E8-a1/radix/scheduler.jsonl",
            result["reasons"],
        )
        self.assertEqual(result["missing"], ["profile:radix"])

    def test_tampered_summary_digest_fails_verification(self):
        case = copy.deepcopy(self.cases["E1-a1"])
        case["manifest"]["files"][0]["sha256"] = "f" * 64
        errors = v.verify_case(case)
        self.assertTrue(errors)
        self.assertTrue(any("digest_mismatch" in e for e in errors))

    def test_cross_attempt_owner_is_rejected(self):
        case = copy.deepcopy(self.cases["E1-a2"])
        for entry in case["manifest"]["files"]:
            if entry.get("present", True):
                entry["owner"]["attempt"] = 1
        result = v.evaluate_acceptance(case)
        self.assertEqual(result["verdict"], "fail")
        self.assertTrue(any(r.startswith("ownership_conflict:") for r in result["reasons"]))

    def test_missing_summary_fails_when_execution_succeeded(self):
        case = copy.deepcopy(self.cases["E1-a1"])
        case["manifest"]["files"] = [
            entry for entry in case["manifest"]["files"] if entry["file_type"] != "summary"
        ]
        result = v.evaluate_acceptance(case)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("profile:radix", result["missing"])
        self.assertIn("profile:naive", result["missing"])

    def test_summary_missing_scenario_is_reported(self):
        case = copy.deepcopy(self.cases["E1-a1"])
        summary_entry = next(
            e for e in case["manifest"]["files"] if e["file_type"] == "summary"
        )
        del summary_entry["content"]["scenarios"]["naive"]["S1-multiturn"]
        old_bytes = summary_entry["bytes"]
        new_data = v.canonical_json_bytes(summary_entry["content"])
        summary_entry["bytes"] = len(new_data)
        import hashlib

        summary_entry["sha256"] = hashlib.sha256(new_data).hexdigest()
        self.assertNotEqual(old_bytes, summary_entry["bytes"])
        result = v.evaluate_acceptance(case)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("scenario:naive:S1-multiturn", result["missing"])


class AcceptanceGateTests(unittest.TestCase):
    def setUp(self):
        self.cases = load_cases()
        self.base = copy.deepcopy(self.cases["E1-a1"])

    def mutate_summary(self, mutator) -> dict:
        case = copy.deepcopy(self.base)
        entry = next(e for e in case["manifest"]["files"] if e["file_type"] == "summary")
        summary = copy.deepcopy(entry["content"])
        mutator(summary)
        set_summary(case, summary)
        return v.evaluate_acceptance(case)

    def test_acceptance_gates_sample_reports_every_reason(self):
        case = self.cases["acceptance-gates"]
        self.assertEqual(v.verify_case(case), [])
        result = v.evaluate_acceptance(case)
        self.assertEqual(result["verdict"], "fail")
        self.assertFalse(result["accepted"])
        self.assertEqual(result["missing"], [])
        self.assertEqual(
            result["reasons"],
            [
                "bench_ok:radix",
                "boot_ok:radix",
                "cleanup_released:radix",
                "process_group_stopped:radix",
                "scenario_bench_ok:radix:S1-multiturn",
                "scenario_errors:radix:S1-multiturn",
                "token_step_within_1:naive:S1-multiturn",
                "token_step_within_1:radix:S1-multiturn",
            ],
        )

    def test_missing_run_ref_is_reported(self):
        case = copy.deepcopy(self.base)
        case["input"].pop("run_ref")
        result = v.evaluate_acceptance(case)
        self.assertIn("run_ref_missing", result["reasons"])
        self.assertEqual(result["verdict"], "fail")

    def test_blank_run_commit_is_reported(self):
        case = copy.deepcopy(self.base)
        case["input"]["run_ref"]["commit"] = "   "
        result = v.evaluate_acceptance(case)
        self.assertIn("run_ref_commit_missing", result["reasons"])
        self.assertNotIn("commit_mismatch", result["reasons"])

    def test_commit_mismatch_is_reported(self):
        result = self.mutate_summary(
            lambda summary: summary.__setitem__("commit", "f" * 40)
        )
        self.assertEqual(result["reasons"], ["commit_mismatch"])

    def test_invalid_expected_pairs_are_reported(self):
        for expected in ([], [["radix"]], [["radix", ""]], [["radix", 1]], "radix"):
            case = copy.deepcopy(self.base)
            case["input"]["expected"] = expected
            result = v.evaluate_acceptance(case)
            self.assertIn("expected_invalid", result["reasons"], expected)
            self.assertEqual(result["missing"], [], expected)
            self.assertEqual(result["verdict"], "fail")

    def test_outside_out_dir_is_reported_and_file_is_unusable(self):
        case = copy.deepcopy(self.base)
        entry = next(e for e in case["manifest"]["files"] if e["file_type"] == "summary")
        entry["relative_path"] = "results/dsh-autoresearch/E1-a2/summary.json"
        result = v.evaluate_acceptance(case)
        self.assertIn(
            "outside_out_dir:results/dsh-autoresearch/E1-a2/summary.json",
            result["reasons"],
        )
        self.assertIn("profile:radix", result["missing"])
        self.assertIn("profile:naive", result["missing"])
        case = copy.deepcopy(self.base)
        entry = next(
            e for e in case["manifest"]["files"] if e["file_type"] == "client_log"
        )
        entry["relative_path"] = "results/dsh-autoresearch/E1-a2/radix/client.jsonl"
        result = v.evaluate_acceptance(case)
        self.assertIn(
            "outside_out_dir:results/dsh-autoresearch/E1-a2/radix/client.jsonl",
            result["reasons"],
        )
        self.assertIn("client_log:radix:S1-multiturn", result["missing"])

    def test_non_relative_path_is_reported(self):
        case = copy.deepcopy(self.base)
        entry = next(e for e in case["manifest"]["files"] if e["file_type"] == "summary")
        entry["relative_path"] = "../escape.json"
        result = v.evaluate_acceptance(case)
        self.assertIn("non_relative_path:../escape.json", result["reasons"])
        self.assertIn("profile:radix", result["missing"])

    def test_bench_gate_failure_is_reported(self):
        result = self.mutate_summary(
            lambda summary: summary["profiles"]["naive"]["server"].__setitem__(
                "bench_ok", False
            )
        )
        self.assertEqual(result["reasons"], ["bench_ok:naive"])

    def test_cleanup_gates_report_both_missing_and_false(self):
        result = self.mutate_summary(
            lambda summary: summary["profiles"]["radix"]["server"]["cleanup"].__setitem__(
                "released", False
            )
        )
        self.assertEqual(result["reasons"], ["cleanup_released:radix"])
        result = self.mutate_summary(
            lambda summary: summary["profiles"]["radix"]["server"]["cleanup"].__setitem__(
                "process_group_stopped", False
            )
        )
        self.assertEqual(result["reasons"], ["process_group_stopped:radix"])
        result = self.mutate_summary(
            lambda summary: summary["profiles"]["radix"]["server"].pop("cleanup")
        )
        self.assertEqual(
            result["reasons"],
            ["cleanup_released:radix", "process_group_stopped:radix"],
        )

    def test_boot_gate_is_reported_when_present_and_bad(self):
        result = self.mutate_summary(
            lambda summary: summary["profiles"]["radix"]["boot"].__setitem__("ok", False)
        )
        self.assertEqual(result["reasons"], ["boot_ok:radix"])
        result = self.mutate_summary(
            lambda summary: summary["profiles"]["naive"].pop("boot")
        )
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["reasons"], [])

    def test_scenario_errors_and_bench_gates_are_reported(self):
        result = self.mutate_summary(
            lambda summary: summary["scenarios"]["radix"]["S1-multiturn"]["client"].__setitem__(
                "errors", 1
            )
        )
        self.assertEqual(result["reasons"], ["scenario_errors:radix:S1-multiturn"])
        result = self.mutate_summary(
            lambda summary: summary["scenarios"]["radix"]["S1-multiturn"]["bench"].__setitem__(
                "errors", 2
            )
        )
        self.assertEqual(result["reasons"], ["scenario_errors:radix:S1-multiturn"])
        result = self.mutate_summary(
            lambda summary: summary["scenarios"]["radix"]["S1-multiturn"]["bench"].__setitem__(
                "ok", False
            )
        )
        self.assertEqual(result["reasons"], ["scenario_bench_ok:radix:S1-multiturn"])

    def test_token_step_gate_accepts_single_side_and_checks_boundary(self):
        result = self.mutate_summary(
            lambda summary: summary["scenarios"]["radix"]["S1-multiturn"]["client"][
                "steps_delta"
            ].__setitem__("mean", 2.0)
        )
        self.assertEqual(result["reasons"], ["token_step_within_1:radix:S1-multiturn"])
        result = self.mutate_summary(
            lambda summary: summary["scenarios"]["radix"]["S1-multiturn"]["engine"][
                "token_step_delta"
            ].__setitem__("mean", -2.0)
        )
        self.assertEqual(result["reasons"], ["token_step_within_1:radix:S1-multiturn"])
        result = self.mutate_summary(
            lambda summary: summary["scenarios"]["radix"]["S1-multiturn"]["client"][
                "steps_delta"
            ].__setitem__("mean", 1.0)
        )
        self.assertEqual(result["verdict"], "pass")
        result = self.mutate_summary(
            lambda summary: summary["scenarios"]["naive"]["S1-multiturn"][
                "client"
            ].pop("steps_delta")
        )
        # naive still has an engine distribution of 1.0, which is within the band.
        self.assertEqual(result["verdict"], "pass")
        result = self.mutate_summary(
            lambda summary: summary["scenarios"]["naive"]["S1-multiturn"][
                "engine"
            ].pop("token_step_delta")
        )
        # The client distribution alone still provides evidence within the band.
        self.assertEqual(result["verdict"], "pass")
        result = self.mutate_summary(
            lambda summary: (
                summary["scenarios"]["naive"]["S1-multiturn"]["client"].pop("steps_delta"),
                summary["scenarios"]["naive"]["S1-multiturn"]["engine"].pop(
                    "token_step_delta"
                ),
            )
        )
        # Without either distribution there is no evidence of a bounded step gap.
        self.assertEqual(result["reasons"], ["token_step_within_1:naive:S1-multiturn"])
        result = self.mutate_summary(
            lambda summary: summary["scenarios"]["naive"]["S1-multiturn"]["engine"].update(
                {"token_step_delta": {"mean": 0.5}}
            )
        )
        self.assertEqual(result["verdict"], "pass")

    def test_token_count_mismatch_within_tolerance_is_accepted(self):
        result = self.mutate_summary(
            lambda summary: summary["scenarios"]["radix"]["S1-multiturn"]["engine"].__setitem__(
                "token_count_mismatch_count", 5
            )
        )
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["reasons"], [])


class HelperTests(unittest.TestCase):
    def test_is_clean_case_path(self):
        self.assertTrue(v._is_clean_case_path("cases/fixture.json"))
        self.assertTrue(v._is_clean_case_path("cases/nested/fixture.json"))
        for value in (
            None,
            "",
            "manifest.json",
            "./cases/fixture.json",
            "cases/../fixture.json",
            "cases//fixture.json",
            "cases\\fixture.json",
            "/cases/fixture.json",
            "C:/cases/fixture.json",
            "cases/fixture.txt",
        ):
            self.assertFalse(v._is_clean_case_path(value), value)

    def test_normalized_relative_path(self):
        self.assertEqual(
            v._normalized_relative_path("results\\E1-a1//summary.json"),
            "results/E1-a1/summary.json",
        )
        self.assertEqual(v._normalized_relative_path("./a.json"), "a.json")
        for value in ("../x", "..", "", "/abs", "C:/abs", "a/../b", None):
            self.assertIsNone(v._normalized_relative_path(value), value)

    def test_is_under_out_dir(self):
        out_dir = "results/dsh-autoresearch/E12-a1"
        self.assertTrue(v._is_under_out_dir(out_dir + "/summary.json", out_dir))
        self.assertTrue(v._is_under_out_dir(out_dir + "/radix/client.jsonl", out_dir))
        self.assertTrue(v._is_under_out_dir(out_dir, out_dir))
        self.assertFalse(
            v._is_under_out_dir("results/dsh-autoresearch/E12-a10/summary.json", out_dir)
        )
        self.assertFalse(v._is_under_out_dir("results/summary.json", out_dir))
        self.assertFalse(v._is_under_out_dir("../" + out_dir + "/x", out_dir))
        self.assertFalse(v._is_under_out_dir("/" + out_dir + "/x", out_dir))
        self.assertFalse(v._is_under_out_dir(out_dir + "/x", ""))
        self.assertFalse(v._is_under_out_dir(out_dir + "/x", None))

    def test_distribution_mean(self):
        self.assertEqual(v._distribution_mean(2), 2.0)
        self.assertEqual(v._distribution_mean({"mean": 1.5, "p50": 9.0}), 1.5)
        self.assertEqual(v._distribution_mean({"p50": 9.0}), 9.0)
        self.assertEqual(v._distribution_mean({"max": 3.0}), 3.0)
        self.assertEqual(v._distribution_mean({"min": 0.5}), 0.5)
        self.assertEqual(v._distribution_mean({"mean": "bad", "p50": 1.0}), 1.0)
        self.assertIsNone(v._distribution_mean({}))
        self.assertIsNone(v._distribution_mean(None))
        self.assertIsNone(v._distribution_mean(True))
        self.assertIsNone(v._distribution_mean(float("nan")))
        self.assertIsNone(v._distribution_mean("1.0"))

    def test_zero_count_and_relative_path_helpers(self):
        self.assertTrue(v._is_zero_count(0))
        self.assertFalse(v._is_zero_count(False))
        self.assertFalse(v._is_zero_count(None))
        self.assertFalse(v._is_zero_count(1))
        self.assertTrue(v._is_relative_local_path("results/a.json"))
        self.assertFalse(v._is_relative_local_path("/etc/passwd"))
        self.assertFalse(v._is_relative_local_path("C:\\x"))
        self.assertFalse(v._is_relative_local_path("a/../b"))
        self.assertFalse(v._is_relative_local_path(""))


class ScenarioCaseTests(unittest.TestCase):
    def setUp(self):
        self.cases = load_cases()

    def test_idempotency_contract(self):
        result = v.evaluate_idempotency(self.cases["idempotency"])
        self.assertEqual(result["experiment_count"], 2)
        r3 = result["results"][2]
        self.assertEqual(r3["outcome"], "rejected")
        self.assertEqual(r3["code"], "conflict")
        self.assertEqual(r3["conflict_fields"], ["gpus_required"])

    def test_same_params_deduplicates(self):
        case = copy.deepcopy(self.cases["idempotency"])
        case["input"]["requests"][2]["params"]["gpus_required"] = 1
        result = v.evaluate_idempotency(case)
        self.assertEqual(result["results"][2]["outcome"], "deduplicated")
        self.assertEqual(result["experiment_count"], 2)

    def test_same_key_different_project_creates_new(self):
        case = copy.deepcopy(self.cases["idempotency"])
        case["input"]["requests"][3]["params"]["idempotency_key"] = "E1-a1"
        case["input"]["requests"][3]["params"]["project"] = "other-project"
        case["input"]["requests"][3]["idempotency_key"] = "E1-a1"
        result = v.evaluate_idempotency(case)
        self.assertEqual(result["experiment_count"], 2)
        self.assertEqual(result["results"][3]["outcome"], "created")

    def test_worktree_isolation_and_g9(self):
        result = v.evaluate_worktree(self.cases["worktree-isolation"])
        by_id = {r["request_id"]: r for r in result["results"]}
        self.assertEqual(by_id["w1"]["outcome"], "created")
        self.assertEqual(by_id["w2"]["code"], "conflict")
        self.assertFalse(by_id["w2"]["fallback"])
        self.assertEqual(by_id["w3"]["isolation"], "none_explicit")
        self.assertEqual(by_id["w4"]["issues"], ["path_escape:../escape.py"])
        self.assertEqual(by_id["w5"]["issues"], ["path_escape:/abs.py"])
        self.assertEqual(
            by_id["w6"]["issues"], ["candidate_changes_requires_worktree"]
        )
        self.assertEqual(
            by_id["w7"]["issues"], ["candidate_changes_requires_worktree"]
        )

    def test_worktree_rejects_missing_content(self):
        case = copy.deepcopy(self.cases["worktree-isolation"])
        case["input"]["requests"][0]["params"]["candidate_changes"] = [
            {"path": "src/candidate.py"}
        ]
        result = v.evaluate_worktree(case)
        self.assertEqual(result["results"][0]["code"], "bad_args")
        self.assertIn("missing_content:src/candidate.py", result["results"][0]["issues"])

    def test_precheck_rejects_even_with_caller_claim(self):
        result = v.evaluate_precheck(self.cases["precheck-manual-trigger"])
        by_id = {r["request_id"]: r for r in result["results"]}
        self.assertEqual(by_id["p1"]["code"], "precheck_failed")
        self.assertEqual(by_id["p1"]["missing_checks"], ["version", "lease"])
        self.assertEqual(by_id["p2"]["decision"], "accepted")
        self.assertEqual(by_id["p2"]["missing_checks"], [])
        self.assertEqual(by_id["p3"]["missing_checks"], ["snapshot", "budget"])

    def test_precheck_rejects_wrong_authorization_and_attempt(self):
        case = copy.deepcopy(self.cases["precheck-manual-trigger"])
        case["input"]["requests"][1]["checks"]["authorization"]["project"] = "other"
        case["input"]["requests"][1]["checks"]["lease"]["attempt"] = 9
        result = v.evaluate_precheck(case)
        self.assertIn("authorization", result["results"][1]["missing_checks"])
        self.assertIn("lease", result["results"][1]["missing_checks"])

    def test_lease_race_single_winner(self):
        result = v.evaluate_lease_race(self.cases["launch-race"])
        self.assertEqual(result["acquired"], ["launch-1", "launch-3"])
        self.assertEqual(
            result["rejected"], [{"request_id": "launch-2", "code": "conflict"}]
        )
        self.assertEqual(len(result["attempts_recorded"]), 2)

    def test_termination_keeps_lease_until_confirmed(self):
        result = v.evaluate_termination(self.cases["termination-unconfirmed"])
        reasons = [t["reason"] for t in result["ticks"]]
        self.assertEqual(reasons, ["attempt_mismatch", "terminate_not_confirmed", "confirmed"])
        self.assertEqual(result["ticks"][0]["lease_state"], "active")
        self.assertEqual(result["ticks"][1]["lease_state"], "active")
        self.assertEqual(result["ticks"][2]["lease_state"], "released")
        self.assertEqual(result["final"]["experiment_state"], "cancelled")
        self.assertTrue(result["final"]["artifacts_retained"])

    def test_termination_survives_terminate_failure(self):
        case = copy.deepcopy(self.cases["termination-unconfirmed"])
        for tick in case["input"]["ticks"]:
            tick["backend"]["terminate"] = {"success": False, "signaled": False}
            tick["backend"]["status"] = {"present": False}
        result = v.evaluate_termination(case)
        self.assertTrue(all(not t["confirmed"] for t in result["ticks"]))
        self.assertEqual(result["final"]["lease_state"], "active")

    def test_late_writeback_attempt_isolation(self):
        result = v.evaluate_late_writeback(self.cases["late-writeback"])
        self.assertEqual(result["accepted"], ["W2"])
        self.assertEqual(result["rejected"], ["W1", "W3"])
        self.assertEqual(result["final_state"], "failed")
        self.assertEqual(result["final_attempt"], 2)

    def test_event_delivery_dedupe_payload_and_queries(self):
        result = v.evaluate_events(self.cases["event-delivery"])
        self.assertEqual(result["stored_count"], 5)
        self.assertEqual(result["deduped_ids"], ["E3"])
        self.assertEqual(len(result["rejected"]), 1)
        self.assertEqual(result["rejected"][0]["event_id"], "E6")
        self.assertEqual(
            result["rejected"][0]["missing_fields"], ["attempt", "manifest_ref"]
        )
        self.assertEqual(result["results"][0]["pending"], 5)
        self.assertEqual(result["results"][1]["delivered_ids"], ["E1", "E2"])
        self.assertEqual(result["results"][1]["acked"], 0)
        self.assertEqual(result["results"][1]["pending"], 5)
        self.assertEqual(result["results"][2]["pending"], 3)
        self.assertEqual(result["results"][3]["delivered_ids"], ["E3", "E4"])
        self.assertEqual(result["results"][3]["acked"], 2)
        self.assertEqual(result["results"][3]["pending"], 1)
        self.assertEqual(result["results"][4]["status"], "acked")
        self.assertEqual(result["results"][5]["status"], "pending")
        self.assertEqual(result["results"][6]["status"], "not_found")

    def test_delivered_but_unacked_event_is_redelivered(self):
        case = copy.deepcopy(self.cases["event-delivery"])
        case["input"]["ops"] = [
            {"op": "pull", "limit": 1, "ack": False},
            {"op": "pull", "limit": 1, "ack": False},
            {"op": "pull", "limit": 1, "ack": True},
            {"op": "query", "event_id": "E1"},
            {"op": "pull", "limit": 1, "ack": False},
        ]
        result = v.evaluate_events(case)
        first, second, third, query_acked, fourth = result["results"]
        self.assertEqual(first["delivered_ids"], ["E1"])
        self.assertEqual(second["delivered_ids"], ["E1"])
        self.assertEqual(second["pending"], 5)
        self.assertEqual(third["delivered_ids"], ["E1"])
        self.assertEqual(third["acked"], 1)
        self.assertEqual(third["pending"], 4)
        self.assertEqual(query_acked["status"], "acked")
        self.assertEqual(fourth["delivered_ids"], ["E2"])

    def test_event_ack_is_idempotent(self):
        case = copy.deepcopy(self.cases["event-delivery"])
        case["input"]["ops"] = [
            {"op": "ack", "event_ids": ["E1", "E1"]},
            {"op": "ack", "event_ids": ["E1"], "ids": ["E1"]},
        ]
        result = v.evaluate_events(case)
        self.assertEqual(result["results"][0]["acked"], 1)
        self.assertEqual(result["results"][0]["pending"], 4)
        self.assertEqual(result["results"][1]["acked"], 0)
        self.assertEqual(result["results"][1]["pending"], 4)

    def test_event_does_not_ack_unknown_id(self):
        case = copy.deepcopy(self.cases["event-delivery"])
        case["input"]["ops"] = [{"op": "ack", "event_ids": ["E99"]}]
        result = v.evaluate_events(case)
        self.assertEqual(result["results"][0]["acked"], 0)

    def test_cancel_retry_lifecycle(self):
        result = v.evaluate_cancel_retry(self.cases["cancel-retry"])
        self.assertEqual(result["final"]["state"], "cancelled")
        self.assertEqual(result["final"]["attempt"], 2)
        self.assertEqual(result["final"]["retries_used"], 2)
        self.assertEqual(result["final"]["lease_state"], "released")
        launch_dirs = [r["run_dir"] for r in result["results"] if r["op"] == "launch"]
        self.assertEqual(
            launch_dirs,
            ["results/dsh-autoresearch/E6-a1", "results/dsh-autoresearch/E6-a2"],
        )
        last = result["results"][-1]
        self.assertEqual(last["code"], "attempts_exhausted")

    def test_zero_max_retries_blocks_retry(self):
        case = copy.deepcopy(self.cases["cancel-retry"])
        case["input"]["max_retries"] = 0
        result = v.evaluate_cancel_retry(case)
        self.assertEqual(result["results"][1]["code"], "attempts_exhausted")
        self.assertEqual(result["results"][1]["retries_used"], 0)
        self.assertEqual(result["final"]["retries_used"], 0)

    def test_cancelled_experiment_is_not_auto_retried(self):
        result = v.evaluate_cancel_retry(self.cases["cancel-retry"])
        cancels = [r for r in result["results"] if r["op"] == "cancel"]
        self.assertTrue(cancels[0]["cancellation_requested"] is False)
        self.assertTrue(cancels[0]["started"] is False)
        self.assertTrue(cancels[1]["cancellation_requested"] is True)

    def test_budget_accumulates_across_attempts(self):
        result = v.evaluate_budget(self.cases["budget-attempts"])
        by_id = {r["experiment_id"]: r for r in result["results"]}
        self.assertEqual(by_id["E7a"]["code"], "attempts_exhausted")
        self.assertEqual(
            by_id["E7a"]["reasons"], ["attempts_exhausted", "budget_exhausted"]
        )
        self.assertEqual(by_id["E7b"]["code"], "attempts_exhausted")
        self.assertEqual(by_id["E7c"]["outcome"], "accepted")
        self.assertEqual(by_id["E7c"]["remaining_after_seconds"], 1700)
        self.assertEqual(by_id["E7d"]["code"], "budget_exhausted")

    def test_escalation_routes_only_defects_requirements_and_anomalies_to_bot(self):
        result = v.evaluate_escalation(self.cases["escalation"])
        for event_id in ("e1", "e2", "e3", "e4", "e5"):
            self.assertEqual(result["routes"][event_id], "software_api")
        for event_id in ("e6", "e7", "e8"):
            self.assertEqual(result["routes"][event_id], "bot")


class ControlSurfaceTests(unittest.TestCase):
    def setUp(self):
        self.case = copy.deepcopy(load_cases()["control-surface"])

    def test_control_surface_sample_documents_drift(self):
        case = load_cases()["control-surface"]
        self.assertEqual(v.verify_case(case), [])
        result = v.evaluate_control(case)
        self.assertEqual(result["direction"], "dsh_to_service")
        self.assertEqual(result["method_count"], 16)
        self.assertEqual(result["coverage_missing"], [])
        self.assertEqual(result["coverage_extra"], [])
        self.assertEqual(
            result["drifted_methods"],
            [
                "ack",
                "budget",
                "cancel",
                "directive",
                "events",
                "gpus",
                "pause",
                "ping",
                "queue",
                "report",
                "resume",
                "retry",
                "status",
            ],
        )
        self.assertNotIn("experiment", result["drifted_methods"])
        self.assertNotIn("submit", result["drifted_methods"])

    def test_retry_rejects_changed_and_requires_previous_state(self):
        calls = self.case["input"]["calls"]
        retry = next(call for call in calls if call["method"] == "retry")
        self.assertEqual(retry["forbidden_result_fields"], ["changed"])
        self.assertEqual(retry["contracts_doc_fields"], ["experiment", "changed"])
        result = v.evaluate_control(self.case)
        entry = next(r for r in result["results"] if r["method"] == "retry")
        self.assertEqual(entry["forbidden_present"], [])
        self.assertEqual(entry["result_required_fields_not_in_doc"], ["previous_state"])
        self.assertTrue(entry["drift_detected"])

    def test_forbidden_result_field_is_reported(self):
        retry = next(
            call for call in self.case["input"]["calls"] if call["method"] == "retry"
        )
        retry["response"]["result"]["changed"] = True
        result = v.evaluate_control(self.case)
        entry = next(r for r in result["results"] if r["method"] == "retry")
        self.assertEqual(entry["forbidden_present"], ["changed"])

    def test_missing_required_result_field_is_reported(self):
        ping = next(
            call for call in self.case["input"]["calls"] if call["method"] == "ping"
        )
        ping["response"]["result"].pop("pid")
        result = v.evaluate_control(self.case)
        entry = result["results"][0]
        self.assertEqual(entry["method"], "ping")
        self.assertEqual(entry["missing_required_fields"], ["pid"])

    def test_coverage_missing_and_extra(self):
        self.case["input"]["calls"] = [
            call for call in self.case["input"]["calls"] if call["method"] != "ping"
        ]
        self.case["input"]["calls"].append(
            {"method": "mystery", "response": {"ok": True, "result": {"x": 1}}}
        )
        result = v.evaluate_control(self.case)
        self.assertEqual(result["method_count"], 16)
        self.assertEqual(result["coverage_missing"], ["ping"])
        self.assertEqual(result["coverage_extra"], ["mystery"])
        self.assertEqual(result["results"][-1]["method"], "mystery")
        self.assertFalse(result["results"][-1]["drift_detected"])

    def test_bad_call_non_object_gets_bad_call_status(self):
        self.case["input"]["calls"].insert(0, "not-a-call")
        result = v.evaluate_control(self.case)
        self.assertEqual(result["results"][0]["status"], "bad_call")
        self.assertIsNone(result["results"][0]["method"])
        self.assertEqual(result["results"][0]["missing_required_fields"], [])
        # Non-object calls do not contribute to coverage or drift lists.
        self.assertEqual(result["method_count"], 16)
        self.assertNotIn(None, result["drifted_methods"])

    def test_error_response_is_recorded_with_code(self):
        self.case["input"]["calls"].insert(
            0,
            {
                "method": "ping",
                "response": {"ok": False, "code": "refused", "error": "bad token"},
            },
        )
        result = v.evaluate_control(self.case)
        entry = result["results"][0]
        self.assertEqual(entry["status"], "error")
        self.assertEqual(entry["code"], "refused")
        self.assertEqual(entry["drift_detected"], False)
        self.assertEqual(result["method_count"], 17)

    def test_error_response_falls_back_to_error_text(self):
        self.case["input"]["calls"].insert(
            0, {"method": "ping", "response": {"ok": False, "error": "bad token"}}
        )
        result = v.evaluate_control(self.case)
        self.assertEqual(result["results"][0]["code"], "bad token")

    def test_non_object_result_is_reported(self):
        self.case["input"]["calls"].insert(
            0, {"method": "ping", "response": {"ok": True, "result": "pong"}}
        )
        result = v.evaluate_control(self.case)
        entry = result["results"][0]
        self.assertEqual(entry["status"], "result_not_object")
        self.assertEqual(
            entry["missing_required_fields"],
            sorted(v.CONTROL_METHOD_RESULT_FIELDS["ping"]),
        )
        self.assertFalse(entry["drift_detected"])

    def test_missing_doc_fields_skips_drift_comparison(self):
        ping = next(
            call for call in self.case["input"]["calls"] if call["method"] == "ping"
        )
        ping.pop("contracts_doc_fields")
        result = v.evaluate_control(self.case)
        entry = result["results"][0]
        self.assertEqual(entry["method"], "ping")
        self.assertEqual(entry["doc_fields_not_in_result"], [])
        self.assertEqual(entry["result_required_fields_not_in_doc"], [])
        self.assertFalse(entry["drift_detected"])
        self.assertNotIn("ping", result["drifted_methods"])

    def test_doc_field_absent_from_result_is_reported(self):
        directive = next(
            call for call in self.case["input"]["calls"] if call["method"] == "directive"
        )
        self.assertEqual(directive["contracts_doc_fields"], ["accepted", "path"])
        result = v.evaluate_control(self.case)
        entry = next(r for r in result["results"] if r["method"] == "directive")
        self.assertEqual(entry["doc_fields_not_in_result"], ["accepted", "path"])


class FeedbackLoopTests(unittest.TestCase):
    def setUp(self):
        self.cases = load_cases()
        self.case = copy.deepcopy(self.cases["feedback-loop"])
        self.entry = copy.deepcopy(self.case["input"]["feedback"][0])

    def evaluate_one(self, mutator) -> dict:
        entry = copy.deepcopy(self.entry)
        mutator(entry)
        case = copy.deepcopy(self.case)
        case["input"]["feedback"] = [entry]
        return v.evaluate_feedback(case)["results"][0]

    def test_feedback_loop_sample_counts(self):
        case = self.cases["feedback-loop"]
        self.assertEqual(v.verify_case(case), [])
        result = v.evaluate_feedback(case)
        self.assertEqual(result["direction"], "service_to_dsh")
        self.assertEqual(result["feedback_count"], 10)
        self.assertEqual(result["valid_count"], 4)
        self.assertEqual(result["invalid_count"], 6)
        valid = [r["attempt"] for r in result["results"] if r["outcome"] == "valid"]
        self.assertEqual(valid, [1, 2, 3, 4])
        errors = {
            r["attempt"]: r["errors"] for r in result["results"] if r["outcome"] == "invalid"
        }
        self.assertEqual(errors[5], ["returned_to_prefix"])
        self.assertEqual(errors[6], ["research_usability_invalid"])
        self.assertEqual(
            errors[7],
            [
                "gate_failed_metrics_mismatch",
                "gate_passed_mismatch",
                "gate_verdict_mismatch",
                "usability_gate_mismatch",
            ],
        )
        self.assertEqual(
            errors[8], ["delta_mismatch:latency_ms", "ratio_mismatch:latency_ms"]
        )
        self.assertEqual(
            errors[9],
            [
                "direction_invalid:score",
                "gate_invalid",
                "tolerance_mode_invalid:score",
                "tolerance_value_invalid:score",
            ],
        )
        self.assertEqual(
            errors[10],
            [
                "comparisons_invalid",
                "gate_invalid",
                "missing_field:manifest_ref",
                "missing_field:run_ref",
            ],
        )

    def test_valid_entry_computes_gate(self):
        result = self.evaluate_one(lambda entry: None)
        self.assertEqual(result["outcome"], "valid")
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["missing_fields"], [])
        self.assertTrue(result["returned_to_ok"])
        self.assertTrue(result["research_usability_ok"])
        self.assertEqual(
            result["computed_gate"],
            {"verdict": "accepted", "passed": True, "failed_metrics": []},
        )
        self.assertEqual(
            result["comparison_results"][0],
            {
                "metric": "ttft_ms",
                "computed_delta": -20.0,
                "computed_ratio": 0.8,
                "computed_verdict": "improved",
                "errors": [],
            },
        )

    def test_improved_regressed_and_inconclusive_band(self):
        result = self.evaluate_one(
            lambda entry: entry["comparisons"]["ttft_ms"].update(
                {"baseline": 100.0, "candidate": 130.0, "delta": 30.0, "ratio": 1.3,
                 "gate": {"verdict": "regressed", "passed": False}}
            ) or entry.update(
                {"gate": {"verdict": "rejected", "passed": False, "failed_metrics": ["ttft_ms"]},
                 "research_usability": "not_usable"}
            )
        )
        self.assertEqual(result["outcome"], "valid")
        self.assertEqual(result["computed_gate"]["verdict"], "rejected")
        result = self.evaluate_one(
            lambda entry: entry["comparisons"]["ttft_ms"].update(
                {"candidate": 104.0, "delta": 4.0, "ratio": 1.04,
                 "gate": {"verdict": "inconclusive", "passed": False}}
            ) or entry.update(
                {"gate": {"verdict": "inconclusive", "passed": False, "failed_metrics": []},
                 "research_usability": "inconclusive"}
            )
        )
        self.assertEqual(result["outcome"], "valid")
        self.assertEqual(result["computed_gate"]["verdict"], "inconclusive")

    def test_absolute_tolerance_and_zero_baseline(self):
        def absolute_zero(entry):
            entry["comparisons"] = {
                "latency_ms": {
                    "metric": "latency_ms",
                    "baseline": 0,
                    "candidate": 5,
                    "delta": 5,
                    "ratio": None,
                    "direction": "lower_better",
                    "tolerance": {"mode": "absolute", "value": 0},
                    "gate": {"verdict": "regressed", "passed": False},
                }
            }
            entry["gate"] = {
                "verdict": "rejected",
                "passed": False,
                "failed_metrics": ["latency_ms"],
            }
            entry["research_usability"] = "not_usable"

        result = self.evaluate_one(absolute_zero)
        self.assertEqual(result["outcome"], "valid")
        comparison = result["comparison_results"][0]
        self.assertEqual(comparison["computed_delta"], 5.0)
        self.assertIsNone(comparison["computed_ratio"])
        self.assertEqual(comparison["computed_verdict"], "regressed")

        def zero_baseline_stated_ratio(entry):
            absolute_zero(entry)
            entry["comparisons"]["latency_ms"]["ratio"] = 0.5

        result = self.evaluate_one(zero_baseline_stated_ratio)
        self.assertEqual(result["outcome"], "invalid")
        self.assertEqual(result["errors"], ["ratio_mismatch:latency_ms"])

    def test_relative_tolerance_boundary_is_inconclusive(self):
        def mutate(entry):
            entry["comparisons"]["ttft_ms"].update(
                {"candidate": 95.0, "delta": -5.0, "ratio": 0.95,
                 "gate": {"verdict": "inconclusive", "passed": False}}
            )
            entry["gate"] = {
                "verdict": "inconclusive",
                "passed": False,
                "failed_metrics": [],
            }
            entry["research_usability"] = "inconclusive"

        result = self.evaluate_one(mutate)
        self.assertEqual(result["outcome"], "valid")
        self.assertEqual(result["comparison_results"][0]["computed_verdict"], "inconclusive")

    def test_returned_to_requires_dsh_prefix(self):
        for value in ("research:session-abc", "dsh:", "DSH:session", "", None):
            result = self.evaluate_one(lambda entry, value=value: entry.__setitem__("returned_to", value))
            self.assertEqual(result["outcome"], "invalid")
            self.assertTrue(
                any(e == "returned_to_prefix" for e in result["errors"]), result["errors"]
            )
            self.assertFalse(result["returned_to_ok"])

    def test_invalid_usability_and_missing_fields(self):
        result = self.evaluate_one(lambda entry: entry.__setitem__("research_usability", "maybe"))
        self.assertEqual(result["errors"], ["research_usability_invalid"])
        self.assertFalse(result["research_usability_ok"])
        result = self.evaluate_one(lambda entry: entry.clear())
        self.assertEqual(result["missing_fields"], sorted(v.FEEDBACK_REQUIRED_FIELDS))
        self.assertEqual(
            result["errors"],
            sorted(f"missing_field:{field}" for field in v.FEEDBACK_REQUIRED_FIELDS),
        )

    def test_invalid_identifiers_and_run_ref(self):
        cases = [
            (lambda entry: entry.__setitem__("experiment_id", " "), "experiment_id_invalid"),
            (lambda entry: entry.__setitem__("attempt", 0), "attempt_invalid"),
            (lambda entry: entry.__setitem__("attempt", True), "attempt_invalid"),
            (lambda entry: entry.__setitem__("manifest_ref", ""), "manifest_ref_invalid"),
            (lambda entry: entry.__setitem__("run_ref", "abc"), "run_ref_invalid"),
            (
                lambda entry: entry["run_ref"].pop("diff_sha256"),
                "run_ref_invalid",
            ),
        ]
        for mutator, expected in cases:
            result = self.evaluate_one(mutator)
            self.assertIn(expected, result["errors"])

    def test_gate_mismatches_are_reported(self):
        result = self.evaluate_one(
            lambda entry: entry["gate"].__setitem__("passed", False)
        )
        self.assertEqual(result["errors"], ["gate_passed_mismatch"])
        result = self.evaluate_one(
            lambda entry: entry["gate"].__setitem__("verdict", "rejected")
        )
        self.assertEqual(result["errors"], ["gate_verdict_mismatch"])
        result = self.evaluate_one(
            lambda entry: entry["gate"].__setitem__("failed_metrics", ["ttft_ms"])
        )
        self.assertEqual(result["errors"], ["gate_failed_metrics_mismatch"])
        result = self.evaluate_one(lambda entry: entry["gate"].pop("failed_metrics"))
        self.assertEqual(result["errors"], ["gate_failed_metrics_mismatch"])
        result = self.evaluate_one(lambda entry: entry.__setitem__("gate", "accepted"))
        self.assertEqual(result["errors"], ["gate_invalid"])

    def test_usability_gate_consistency(self):
        result = self.evaluate_one(
            lambda entry: entry.__setitem__("research_usability", "not_usable")
        )
        self.assertEqual(result["errors"], ["usability_gate_mismatch"])
        self.assertTrue(result["research_usability_ok"])
        result = self.evaluate_one(
            lambda entry: entry.__setitem__("research_usability", "inconclusive")
        )
        self.assertEqual(result["errors"], ["usability_gate_mismatch"])

    def test_comparison_validation_errors(self):
        cases = [
            (
                lambda entry: entry["comparisons"].update({"ttft_ms": "fast"}),
                "comparison_not_object:ttft_ms",
            ),
            (
                lambda entry: entry["comparisons"]["ttft_ms"].__setitem__("metric", "other"),
                "metric_key_mismatch:ttft_ms",
            ),
            (
                lambda entry: entry["comparisons"]["ttft_ms"].__setitem__("baseline", "100"),
                "numeric_invalid:ttft_ms",
            ),
            (
                lambda entry: entry["comparisons"]["ttft_ms"].__setitem__("delta", -10.0),
                "delta_mismatch:ttft_ms",
            ),
            (
                lambda entry: entry["comparisons"]["ttft_ms"].__setitem__("ratio", 0.9),
                "ratio_mismatch:ttft_ms",
            ),
            (
                lambda entry: entry["comparisons"]["ttft_ms"].__setitem__("direction", "sideways"),
                "direction_invalid:ttft_ms",
            ),
            (
                lambda entry: entry["comparisons"]["ttft_ms"].__setitem__(
                    "tolerance", {"mode": "percent", "value": 0.05}
                ),
                "tolerance_mode_invalid:ttft_ms",
            ),
            (
                lambda entry: entry["comparisons"]["ttft_ms"].__setitem__(
                    "tolerance", {"mode": "relative", "value": -0.1}
                ),
                "tolerance_value_invalid:ttft_ms",
            ),
            (
                lambda entry: entry["comparisons"]["ttft_ms"].pop("gate"),
                "comparison_gate_missing:ttft_ms",
            ),
            (
                lambda entry: entry["comparisons"]["ttft_ms"]["gate"].__setitem__(
                    "verdict", "inconclusive"
                ),
                "comparison_gate_verdict_mismatch:ttft_ms",
            ),
            (
                lambda entry: entry["comparisons"]["ttft_ms"]["gate"].__setitem__(
                    "passed", False
                ),
                "comparison_gate_passed_mismatch:ttft_ms",
            ),
        ]
        for mutator, expected in cases:
            result = self.evaluate_one(mutator)
            self.assertIn(expected, result["errors"], expected)
            self.assertEqual(result["outcome"], "invalid")

    def test_comparison_gate_mismatch_is_propagated_into_entry_errors(self):
        result = self.evaluate_one(
            lambda entry: entry["comparisons"]["ttft_ms"]["gate"].__setitem__(
                "verdict", "regressed"
            )
        )
        self.assertEqual(result["errors"], ["comparison_gate_verdict_mismatch:ttft_ms"])
        self.assertEqual(
            result["comparison_results"][0]["errors"],
            ["comparison_gate_verdict_mismatch:ttft_ms"],
        )

    def test_comparisons_must_be_non_empty_object(self):
        for value in ({}, [], "none", None):
            result = self.evaluate_one(
                lambda entry, value=value: entry.__setitem__("comparisons", value)
            )
            self.assertIn("comparisons_invalid", result["errors"])
            self.assertEqual(result["outcome"], "invalid")


class ManifestIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.manifest = load_manifest()

    def test_tampered_case_digest_is_detected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"][0]["sha256"] = "0" * 64
        errors = v.verify_manifest(SAMPLES, manifest)
        self.assertTrue(any("sha256 mismatch" in e for e in errors))

    def test_tampered_case_bytes_is_detected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"][0]["bytes"] += 1
        errors = v.verify_manifest(SAMPLES, manifest)
        self.assertTrue(any("bytes mismatch" in e for e in errors))

    def test_duplicate_case_id_is_detected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"].append(dict(manifest["cases"][0]))
        errors = v.verify_manifest(SAMPLES, manifest)
        self.assertTrue(any("duplicate case_id" in e for e in errors))

    def test_absolute_case_path_is_detected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"][0]["path"] = "/etc/passwd"
        errors = v.verify_manifest(SAMPLES, manifest)
        self.assertTrue(any("relative path under cases/" in e for e in errors))

    def test_parent_traversal_path_is_detected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"][0]["path"] = "../manifest.json"
        errors = v.verify_manifest(SAMPLES, manifest)
        self.assertTrue(any("relative path under cases/" in e for e in errors))

    def test_missing_case_file_is_detected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"][0]["path"] = "cases/nope.json"
        errors = v.verify_manifest(SAMPLES, manifest)
        self.assertTrue(any("case file missing" in e for e in errors))

    def test_unknown_gap_reference_is_detected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["gaps"][0]["cases"] = ["no-such-case"]
        errors = v.verify_manifest(SAMPLES, manifest)
        self.assertTrue(any("unknown case" in e for e in errors))

    def test_duplicate_gap_is_detected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["gaps"].append(dict(manifest["gaps"][0]))
        errors = v.verify_manifest(SAMPLES, manifest)
        self.assertTrue(any("duplicate gap id" in e for e in errors))

    def test_gap_lists_case_but_case_omits_gap_is_detected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["gaps"][0]["cases"] = ["E1-a1"]
        errors = v.verify_manifest(SAMPLES, manifest)
        self.assertTrue(
            any(
                "gap G1 lists case E1-a1 but case does not list the gap" in e
                for e in errors
            ),
            errors,
        )

    def test_case_lists_gap_but_gap_omits_case_is_detected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["gaps"][0]["cases"] = [
            c for c in manifest["gaps"][0]["cases"] if c != "idempotency"
        ]
        errors = v.verify_manifest(SAMPLES, manifest)
        self.assertTrue(
            any("case idempotency lists gap G1" in e for e in errors),
            errors,
        )

    def test_duplicate_gap_case_reference_is_detected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["gaps"][0]["cases"].append("idempotency")
        errors = v.verify_manifest(SAMPLES, manifest)
        self.assertTrue(any("duplicate case reference" in e for e in errors))

    def test_duplicate_contract_gap_entry_is_detected(self):
        # Point a fixture directory through verify_samples on committed files
        # because contract_gaps lives inside the case JSON, not the manifest.
        report = v.verify_samples(FIXTURES / "duplicate-gap-ref")
        self.assertTrue(
            any("duplicate contract_gaps" in e for e in report["manifest_errors"])
        )
        self.assertEqual(v.exit_code_for(report), 1)
        self.assertEqual(report["manifest_errors"], v.verify_manifest(FIXTURES / "duplicate-gap-ref"))

    def test_case_referencing_unknown_gap_is_detected(self):
        errors = v.verify_manifest(FIXTURES / "case-extra-gap")
        self.assertTrue(any("case fixture-case lists gap G2" in e for e in errors))
        self.assertEqual(
            errors,
            ["case fixture-case lists gap G2 but gap does not list the case"],
        )

    def test_manifest_must_be_object_and_have_cases(self):
        errors = v.verify_manifest(SAMPLES, [])
        self.assertEqual(errors, ["manifest must be an object"])
        errors = v.verify_manifest(SAMPLES, {"contract": "x"})
        self.assertTrue(errors)
        self.assertTrue(any("manifest.cases" in e for e in errors))

    def test_exit_code_helper(self):
        self.assertEqual(v.exit_code_for({"fatal": ["x"]}), 2)
        self.assertEqual(v.exit_code_for({"manifest_errors": ["x"], "failed": 0}), 1)
        self.assertEqual(v.exit_code_for({"fatal": [], "manifest_errors": [], "failed": 1}), 1)
        self.assertEqual(
            v.exit_code_for({"fatal": [], "manifest_errors": [], "failed": 0, "ok": True}),
            0,
        )


class StructuralValidationTests(unittest.TestCase):
    def setUp(self):
        self.cases = load_cases()

    def test_unknown_kind_is_reported(self):
        case = copy.deepcopy(self.cases["escalation"])
        case["kind"] = "mystery"
        self.assertTrue(any("unknown case kind" in e for e in v.verify_case(case)))

    def test_missing_required_field_is_reported(self):
        case = copy.deepcopy(self.cases["escalation"])
        del case["expected"]
        self.assertTrue(any("case missing expected" in e for e in v.verify_case(case)))

    def test_empty_source_is_reported(self):
        case = copy.deepcopy(self.cases["escalation"])
        case["source"] = "   "
        self.assertTrue(any("source" in e for e in v.verify_case(case)))

    def test_terminal_event_missing_judgement_is_reported(self):
        case = copy.deepcopy(self.cases["event-delivery"])
        publish = case["input"]["publish"][0]
        del publish["payload"]["research_usability"]
        errors = v.verify_case(case)
        self.assertTrue(any("research_usability" in e for e in errors))

    def test_acceptance_manifest_entry_shape_is_checked(self):
        case = copy.deepcopy(self.cases["E1-a1"])
        entry = case["manifest"]["files"][0]
        del entry["sha256"]
        errors = v.verify_case(case)
        self.assertTrue(any("missing sha256" in e for e in errors))

    def test_canonical_bytes_are_stable(self):
        obj = {"b": 1, "a": [1, 2]}
        self.assertEqual(v.canonical_json_bytes(obj), b'{"a":[1,2],"b":1}')
        rows = [{"b": 1}, {"a": 2}]
        self.assertEqual(
            v.canonical_jsonl_bytes(rows), b'{"b":1}\n{"a":2}\n'
        )


if __name__ == "__main__":
    unittest.main()
