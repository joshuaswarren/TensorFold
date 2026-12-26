#!/usr/bin/env python3
"""Unit tests for tools/moe_grouped_audit.py (issue #3622 census)."""
import copy
from pathlib import Path
import sys
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import moe_grouped_audit as audit  # noqa: E402

REPO_ROOT = TOOLS_DIR.parent


class CensusIntegrityTest(unittest.TestCase):
    """The committed census must stay honest against the live checkout."""

    def test_all_pins_resolve_on_head(self):
        bad = audit.check_pins(REPO_ROOT)
        self.assertEqual([], bad, "stale pins - dispatch moved, re-audit these cells")

    def test_every_routed_dispatch_family_is_classified(self):
        files = audit.routed_dispatch_files(REPO_ROOT)
        census_fams = {f for (f, _b) in audit.CENSUS}
        unclassified = set(files) - census_fams - audit.NO_MOE
        self.assertEqual(set(), unclassified,
                         "families with routed-dispatch files missing from the census")

    def test_no_moe_families_have_no_dispatch_files(self):
        files = audit.routed_dispatch_files(REPO_ROOT)
        phantom = {f: files[f] for f in audit.NO_MOE if f in files}
        self.assertEqual({}, phantom, "no-moe families that gained dispatch code - re-audit")

    def test_known_gaps_are_exactly_the_per_token_cells(self):
        gaps = sorted((f, b) for (f, b), c in audit.CENSUS.items() if c["v"] == "per-token")
        self.assertEqual(
            [("ling", "cpu"), ("ling", "metal"), ("qwen4", "vulkan")], gaps,
            "issue #3622 gap set changed - one PR per gap")


class MechanismTest(unittest.TestCase):
    """The pin check must actually fail when the source moves."""

    def test_stale_pin_is_reported(self):
        original = audit.CENSUS
        audit.CENSUS = copy.deepcopy(original)
        fam, be = ("ling", "metal")
        pin = list(audit.CENSUS[(fam, be)]["pins"][0])
        pin[1] = 999999  # move the pin to a line that does not exist
        audit.CENSUS[(fam, be)]["pins"][0] = tuple(pin)
        try:
            bad = audit.check_pins(REPO_ROOT)
        finally:
            audit.CENSUS = original
        self.assertTrue(any(b[0] == fam and b[1] == be for b in bad))

    def test_dispatch_detector_spellings(self):
        # Host-side per-pair forwards name nothing launchy — they must still hit.
        for line in ["e.one(pick, rows)", "rows.mlp(slot)", "enc.dispatchGroups(g)",
                     "launchMoe(items)", "e.encodeGu(j)"]:
            self.assertTrue(audit.DISPATCH_HINT.search(line), line)
        # Config vocabulary alone is not dispatch.
        self.assertFalse(audit.DISPATCH_HINT.search("expert_gate.up.down dims"))

    def test_native_adapter_attribution(self):
        fams = ["qwen27", "nemochonk", "qwen3_5"]
        self.assertEqual(audit.native_family("zig/src/native/x.zig",
                                             'const q = tf.qwen27;', fams), "qwen27")
        self.assertEqual(audit.native_family("zig/src/native/x.zig",
                                             'const q = @import("qwen35");', fams), "qwen3_5")
        self.assertEqual(audit.native_family("zig/src/native/nemochonk_metal.zig",
                                             '', fams), "nemochonk")
        self.assertIsNone(audit.native_family("zig/src/native/x.zig",
                                              '@import("qwen35"); const q = tf.qwen27;', fams))


if __name__ == "__main__":
    unittest.main()
