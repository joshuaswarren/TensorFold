"""Tests for tools/draft_depth_audit.py (#3621 census)."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import draft_depth_audit as a


class TestCensus(unittest.TestCase):
    def test_pins_resolve(self):
        bad = a.check_pins(ROOT)
        self.assertEqual(bad, [], f"stale pins: {bad}")

    def test_no_unclassified_selection_files(self):
        files = a.selection_files(ROOT)
        pinned = {p for cell in a.CENSUS.values() for p, _l, _n in cell.get("pins", [])}
        census_fams = {f for (f, _c) in a.CENSUS}
        leftover = [rel for fam in census_fams & set(files) for rel in files[fam]
                    if rel not in pinned and rel not in a.EXEMPT_FILES]
        self.assertEqual(leftover, [], f"unclassified selection files: {leftover}")

    def test_every_family_classified(self):
        fam_root = os.path.join(ROOT, a.FAMILIES)
        all_fams = {d for d in os.listdir(fam_root)
                    if os.path.isdir(os.path.join(fam_root, d))}
        known = {f for (f, _c) in a.CENSUS} | a.NO_DRAFTER
        self.assertEqual(all_fams - known, set(), "new families need a census row")

    def test_verdicts_known(self):
        allowed = {"priced", "chances", "modeled", "acceptance", "fixed", "family-rule", "none"}
        for key, cell in a.CENSUS.items():
            self.assertIn(cell["v"], allowed, key)
            self.assertTrue(cell.get("pins"), key)

    def test_stale_pin_detected(self):
        # A needle that cannot appear must surface as a stale pin.
        a.CENSUS[("_probe_", "x")] = dict(v="fixed", pins=[
            ("zig/src/families/ling/lanes.zig", 265, "needle-that-is-not-there")])
        try:
            bad = a.check_pins(ROOT)
        finally:
            del a.CENSUS[("_probe_", "x")]
        self.assertTrue(any(b[0] == "_probe_" for b in bad))


if __name__ == "__main__":
    unittest.main()
