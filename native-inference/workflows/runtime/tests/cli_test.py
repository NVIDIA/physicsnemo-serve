"""Exercise the standalone runner against an installed CPU mock fixture."""

import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


RUNNER = None
CONFIG = None


class StandaloneRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if RUNNER is None or CONFIG is None:
            raise unittest.SkipTest("run this script with --runner and --config")

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.configuration = json.loads(CONFIG.read_text())
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps(self.configuration))
        self.request = self.root / "request.json"
        self.values = [0, 1, -1, 4]
        self.request.write_text(
            json.dumps(
                {
                    "request_id": "standalone-cpu-case",
                    "parameters": {"values": self.values},
                    "output_dir": str(self.root / "attempt"),
                    "inputs": {},
                }
            )
        )

    def invoke(self, *arguments, expected=0):
        result = subprocess.run(
            [str(RUNNER), *map(str, arguments)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def enable_raw_output(self):
        self.configuration["tensor_adapter"]["outputs"]["output"]["codec"] = (
            "raw-fp32-le"
        )
        self.config.write_text(json.dumps(self.configuration))

    def test_help(self):
        result = self.invoke("--help")
        self.assertIn("pnms-native-run", result.stdout)
        self.assertEqual(result.stderr, "")

    def test_self_test(self):
        result = self.invoke("--config", self.config, "--self-test")
        self.assertEqual(json.loads(result.stdout)["status"], "passed")

    def test_request_to_stdout(self):
        result = self.invoke("--config", self.config, "--request", self.request)
        document = json.loads(result.stdout)
        self.assertEqual(document["payload"], {"values": self.values})
        self.assertEqual(document["metadata"]["session_load_count"], 1)

    def test_request_and_startup_reports(self):
        output = self.root / "result.json"
        startup = self.root / "startup.json"
        result = self.invoke(
            "--config",
            self.config,
            "--request",
            self.request,
            "--output",
            output,
            "--startup-report",
            startup,
        )
        self.assertEqual(result.stdout, "")
        self.assertEqual(
            json.loads(output.read_text())["payload"], {"values": self.values}
        )
        self.assertEqual(json.loads(startup.read_text())["status"], "passed")

    def test_request_and_self_test_modes_are_exclusive(self):
        result = self.invoke(
            "--config",
            self.config,
            "--request",
            self.request,
            "--self-test",
            expected=2,
        )
        self.assertEqual(result.stdout, "")
        self.assertIn("usage:", result.stderr)

    def test_missing_config(self):
        result = self.invoke(
            "--config", self.root / "missing.json", "--self-test", expected=1
        )
        self.assertEqual(result.stdout, "")
        self.assertIn("cannot read JSON file", result.stderr)

    def test_startup_mismatch_prevents_request_and_report_publication(self):
        self.configuration["models"]["primary"]["self_test"]["expected_outputs"][
            "output"
        ][0] = 99
        self.config.write_text(json.dumps(self.configuration))
        output = self.root / "result.json"
        startup = self.root / "startup.json"
        result = self.invoke(
            "--config",
            self.config,
            "--request",
            self.request,
            "--output",
            output,
            "--startup-report",
            startup,
            expected=1,
        )
        self.assertEqual(result.stdout, "")
        self.assertIn("self_test output mismatch", result.stderr)
        self.assertFalse(output.exists())
        self.assertFalse(startup.exists())
        self.assertFalse((self.root / "attempt").exists())

    def test_existing_result_is_preserved(self):
        output = self.root / "result.json"
        output.write_text("previous result\n")
        result = self.invoke(
            "--config",
            self.config,
            "--request",
            self.request,
            "--output",
            output,
            expected=1,
        )
        self.assertEqual(result.stdout, "")
        self.assertIn("already exists", result.stderr)
        self.assertEqual(output.read_text(), "previous result\n")

    def test_existing_result_leaves_no_raw_output_and_allows_retry(self):
        self.enable_raw_output()
        attempt = self.root / "attempt"
        output = self.root / "result.json"
        startup = self.root / "startup.json"
        output.write_text("previous result\n")
        arguments = (
            "--config",
            self.config,
            "--request",
            self.request,
            "--output",
            output,
            "--startup-report",
            startup,
        )
        result = self.invoke(*arguments, expected=1)
        self.assertIn("already exists", result.stderr)
        self.assertEqual(output.read_text(), "previous result\n")
        self.assertFalse(attempt.exists(), "rejected request created raw output")
        self.assertFalse(startup.exists(), "rejected request wrote a startup report")

        output.unlink()
        self.invoke(*arguments)
        raw_output = attempt / "output.f32"
        self.assertEqual(raw_output.read_bytes(), struct.pack("<4f", *self.values))
        self.assertEqual(
            json.loads(output.read_text())["artifacts"][0]["path"], raw_output.name
        )
        self.assertEqual(json.loads(startup.read_text())["status"], "passed")

    def test_result_cannot_alias_raw_output(self):
        self.enable_raw_output()
        attempt = self.root / "attempt"
        startup = self.root / "startup.json"
        self.invoke(
            "--config",
            self.config,
            "--request",
            self.request,
            "--output",
            attempt / "output.f32",
            "--startup-report",
            startup,
            expected=1,
        )
        self.assertFalse(attempt.exists(), "rejected alias created raw output")
        self.assertFalse(startup.exists(), "rejected alias wrote a startup report")

        output = attempt / "result.json"
        self.invoke(
            "--config", self.config, "--request", self.request, "--output", output
        )
        self.assertEqual(
            json.loads(output.read_text())["artifacts"][0]["path"], "output.f32"
        )

    def test_raw_result_case_alias_follows_filesystem(self):
        self.enable_raw_output()
        probe = self.root / "CaseProbe"
        probe.touch()
        case_sensitive = not (self.root / "caseprobe").exists()
        probe.unlink()
        attempt = self.root / "attempt"
        output = attempt / "output.F32"
        startup = self.root / "startup.json"
        result = self.invoke(
            "--config",
            self.config,
            "--request",
            self.request,
            "--output",
            output,
            "--startup-report",
            startup,
            expected=0 if case_sensitive else 1,
        )
        if case_sensitive:
            self.assertEqual(
                json.loads(output.read_text())["artifacts"][0]["path"], "output.f32"
            )
            self.assertEqual(
                (attempt / "output.f32").read_bytes(), struct.pack("<4f", *self.values)
            )
        else:
            self.assertIn("aliases raw tensor output", result.stderr)
            self.assertFalse(attempt.exists(), "rejected case alias created raw output")
            self.assertFalse(
                startup.exists(), "rejected case alias wrote a startup report"
            )

    def test_failed_request_still_publishes_successful_startup_report(self):
        self.enable_raw_output()
        malformed = self.root / "malformed.json"
        malformed.write_text("{")
        request_with_invalid_path = self.root / "invalid-attempt.json"
        invalid_attempt = json.loads(self.request.read_text())
        invalid_attempt["output_dir"] = str(self.root / ("x" * 256))
        request_with_invalid_path.write_text(json.dumps(invalid_attempt))
        for request in (
            self.root / "missing.json",
            malformed,
            request_with_invalid_path,
        ):
            with self.subTest(request=request.name):
                startup = self.root / f"{request.stem}-startup.json"
                self.invoke(
                    "--config",
                    self.config,
                    "--request",
                    request,
                    "--startup-report",
                    startup,
                    expected=1,
                )
                self.assertTrue(
                    startup.is_file(),
                    "request failure suppressed the passed startup report",
                )
                self.assertEqual(json.loads(startup.read_text())["status"], "passed")
                self.assertFalse((self.root / "attempt").exists())

    def test_invalid_request_does_not_reserve_raw_output_path(self):
        self.enable_raw_output()
        request = json.loads(self.request.read_text())
        del request["parameters"]
        self.request.write_text(json.dumps(request))
        attempt = self.root / "attempt"
        attempt.mkdir()
        startup = attempt / "output.f32"
        result = self.invoke(
            "--config",
            self.config,
            "--request",
            self.request,
            "--startup-report",
            startup,
            expected=1,
        )
        self.assertIn("parameters", result.stderr)
        self.assertEqual(json.loads(startup.read_text())["status"], "passed")

    def test_existing_startup_report_is_preserved(self):
        startup = self.root / "startup.json"
        startup.write_text("previous startup report\n")
        result = self.invoke(
            "--config",
            self.config,
            "--self-test",
            "--startup-report",
            startup,
            expected=1,
        )
        self.assertEqual(result.stdout, "")
        self.assertIn("already exists", result.stderr)
        self.assertEqual(startup.read_text(), "previous startup report\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    selected, remaining = parser.parse_known_args()
    RUNNER = selected.runner.resolve()
    CONFIG = selected.config.resolve()
    unittest.main(argv=[sys.argv[0], *remaining])
