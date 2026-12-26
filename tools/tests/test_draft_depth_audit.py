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

    def test_selection_detector_spellings(self):
        # Spellings the shipped regexes must see (found live in the tree):
        # bare ask reads, Facts step times, and provider-side Proposer tables.
        for line in ["if (r.depth != 0) return error.NoDraftHead;",
                     "for (requests) |req| if (req.depth == 0) continue;",
                     "head[1] = @intCast(r.depth);",
                     "var cfg = draftPlan(r.depth, room, shared);"]:
            self.assertTrue(a.CONSUMES_ASK.search(line), line)
        for line in [".step_ms = x.step_ms",
                     "d.step_ms = ema(d.step_ms, dt)"]:
            self.assertTrue(a.PRODUCES_FACTS.search(line), line)
        for line in ["const Proposer = lanes.proposer.Proposer;",
                     ".step_ms = 2,"]:
            self.assertTrue(a.NEW_DRAFTER.search(line), line)
        # Test blocks exercise the contract without being selection code.
        fake = 'test "x" {\n    return .{ .depth = 2, .step_ms = 0.5 };\n}\n'
        self.assertFalse(a.NEW_DRAFTER.search(a.non_test_text(fake)))
        self.assertIn(".step_ms", a.non_test_text("const x = .{ .step_ms = 1 };\n"))

    def test_native_adapter_attribution(self):
        fams = ["qwen27", "llama", "qwen3_5"]
        self.assertEqual(a.native_family("zig/src/native/x.zig",
                                         'const q = tf.qwen27;', fams), "qwen27")
        self.assertEqual(a.native_family("zig/src/native/x.zig",
                                         'const q = @import("qwen35");', fams), "qwen3_5")
        self.assertEqual(a.native_family("zig/src/native/qwen27_draft.zig",
                                         '', fams), "qwen27")
        # Multi-family dispatchers and unattributed files stay generic.
        self.assertIsNone(a.native_family("zig/src/native/x.zig",
                                          '@import("qwen35"); const q = tf.qwen27;', fams))
        self.assertIsNone(a.native_family("zig/src/native/x.zig", '', fams))


if __name__ == "__main__":
    unittest.main()
