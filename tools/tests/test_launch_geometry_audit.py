"""Tests for tools/launch_geometry_audit.py (#4951 census)."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import launch_geometry_audit as a


class TestCensus(unittest.TestCase):
    def test_check_clean(self):
        _sites, errors = a.check(ROOT)
        self.assertEqual(errors, [], f"audit errors: {errors}")

    def test_scan_finds_launch_sites(self):
        sites, _unres = a.scan(ROOT)
        self.assertGreater(len(sites), 700, "site scan shrank - parser broke")
        classes = {c for _p, _l, _e, c in sites}
        self.assertIn("runtime-sm", classes)
        self.assertIn("workload", classes)

    def test_every_scanned_fixed_site_pinned(self):
        pinned = {(p, l) for p, l, _n, _v, _note in a.FIXED}
        sites, _unres = a.scan(ROOT)
        loose = [(p, l) for p, l, _e, c in sites
                 if c == "fixed" and not a.TEST_FILE.search(p)
                 and (os.path.relpath(p, ROOT), l) not in pinned]
        self.assertEqual(loose, [], f"new fixed-geometry sites: {loose}")

    def test_every_gate_line_pinned(self):
        pinned = {(p, l) for p, l, _n, _k, _note in a.GATES}
        loose = [(p, l, t) for p, l, t in a.gate_hits(ROOT)
                 if (os.path.relpath(p, ROOT), l) not in pinned]
        self.assertEqual(loose, [], f"new device-prop gates: {loose}")

    def test_verdicts_known(self):
        kinds = {"envelope-exact", "envelope-threshold", "capability",
                 "support", "guard", "test-double"}
        for p, l, n, k, note in a.GATES:
            self.assertIn(k, kinds, f"{p}:{l}")
        verdicts = {"single-cta", "shape-const", "test", "param"}
        for p, l, n, v, note in a.FIXED:
            self.assertIn(v, verdicts, f"{p}:{l}")

    def test_stale_gate_pin_detected(self):
        a.GATES.append(("zig/src/cuda/w4a8.zig", 85,
                        "needle-that-is-not-there", "capability", "probe"))
        try:
            _sites, errors = a.check(ROOT)
        finally:
            a.GATES.pop()
        self.assertTrue(any("stale pin" in e for e in errors))

    def test_unpinned_fixed_detected(self):
        dropped = a.FIXED.pop(0)
        try:
            _sites, errors = a.check(ROOT)
        finally:
            a.FIXED.insert(0, dropped)
        self.assertTrue(any("unpinned fixed site" in e for e in errors),
                        f"no unpinned-site error in {errors}")


if __name__ == "__main__":
    unittest.main()
