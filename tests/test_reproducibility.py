"""Tests verifying byte-identical reproducibility and CLI execution."""

from __future__ import annotations

import subprocess
import sys
import unittest

from hbc_mas.evaluation import canonical_json, run_evaluation


class TestReproducibility(unittest.TestCase):
    def test_evaluation_is_byte_identical_across_runs(self) -> None:
        first = run_evaluation()
        second = run_evaluation()
        self.assertEqual(first["reproducibility_sha256"], second["reproducibility_sha256"])
        self.assertEqual(canonical_json(first), canonical_json(second))

    def test_demo_cli_verify_reproducibility_exits_zero(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "hbc_mas.demo", "--verify-reproducibility"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}")
        self.assertIn("Reproducibility check PASSED", proc.stdout)
        self.assertIn("Reproducibility SHA-256:", proc.stdout)


if __name__ == "__main__":
    unittest.main()
