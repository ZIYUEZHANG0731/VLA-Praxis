"""Check paired statistics without any research inputs."""
import io
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replication"))
from paired import compare, EXAMPLE, holm_adjust


class PairedTests(unittest.TestCase):
    def test_holm_preserves_order_and_ties(self):
        raw = [Fraction(n, 100) for n in (40, 1, 6, 1, 95)]
        self.assertEqual(holm_adjust(raw), [Fraction(n, 100) for n in (80, 5, 18, 5, 95)])
        self.assertEqual(holm_adjust([Fraction(1, 5)]), [Fraction(1, 5)])
        self.assertEqual(holm_adjust([0, Fraction(3, 4), 1]), [0, 1, 1])
        self.assertEqual(holm_adjust([0.05, 0.06, 0.07]), [0.05 * 3] * 3)

    def test_holm_invalid_input(self):
        for raw in ([], [1.01], [-0.1], [float("nan")], [float("inf")]):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                holm_adjust(raw)

    def test_cli_family_is_complete_before_reporting(self):
        cmd = [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve().parents[1]
                                                      / "replication/paired.py")]
        with tempfile.TemporaryDirectory() as folder:
            x, y = (Path(folder) / name for name in ("x.csv", "y.csv"))
            x.write_text(EXAMPLE, encoding="utf-8")
            y.write_text(EXAMPLE.splitlines()[0] + "\n" +
                         "".join(f"lift,{i},0,0,1\n" for i in range(5)), encoding="utf-8")
            def invoke(*paths):
                return subprocess.run(cmd + [arg for p in paths for arg in ("--csv", str(p))],
                                      capture_output=True, text=True)

            single = invoke(x)
            self.assertEqual(single.returncode, 0, single.stderr)
            self.assertIn("sign-flip p = 0.625", single.stdout)
            multi = invoke(x, y)
            self.assertEqual(multi.returncode, 0, multi.stderr)
            self.assertIn("Holm-adjusted p = 0.125", multi.stdout)
            self.assertIn("Holm-adjusted p = 0.625", multi.stdout)
            self.assertNotIn(folder, multi.stdout)
            self.assertNotEqual(invoke(x, x).returncode, 0)
            y.write_text("broken\n", encoding="utf-8")
            invalid = invoke(x, y)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertEqual(invalid.stdout, "")

    def test_repeats_stay_together(self):
        r = compare(io.StringIO(EXAMPLE))
        self.assertEqual(r, dict(starts=4, pairs=8, baseline=3, candidate=5,
                                 delta_pp=25.0, p=Fraction(5, 8), interval=(0, 50)))
        lines = EXAMPLE.splitlines()
        self.assertEqual(r, compare(io.StringIO("\n".join(lines[:1] + lines[:0:-1]))))

    def test_ties_and_same_labels_in_different_tasks(self):
        r = compare(io.StringIO("task,start,repeat,baseline,candidate\na,X,0,1,1\nb,X,0,0,0\n"))
        self.assertEqual((r['starts'], r['p'], r['interval']), (2, 1, (0, 0)))

    def test_invalid_pairs(self):
        for data in ("", EXAMPLE.splitlines()[0], EXAMPLE + "sort,A,0,1,1\n",
                     EXAMPLE.replace("stack,C,1,1,1", ""), EXAMPLE + "extra,X,0,0,2\n",
                     EXAMPLE.replace("sort,A,0,0,1", "sort,A,0,1"),
                     EXAMPLE.replace("sort,A,0,0,1", "sort,A,0,0,1,0")):
            with self.subTest(data=data), self.assertRaises(ValueError):
                compare(io.StringIO(data))


if __name__ == "__main__":
    unittest.main()
