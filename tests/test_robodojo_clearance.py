"""Offline tests for the autonomous clearance trial. No client or API access."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'benchmarks/robodojo-x5'
LOGS = ROOT / 'pack-results/robodojo-official/console-logs/native-clear-20261214'
with patch.object(sys, 'path', [str(DATA), *sys.path]):
    import check_clear_trial as audit
    import hold_clearance as hold


class ClearanceTest(unittest.TestCase):
    def test_stationary_texture_and_loss(self):
        frame = np.random.default_rng(7).integers(0, 255, (480, 640, 3), dtype=np.uint8)
        self.assertLess(hold.wrist_lock(frame, frame)['median_px'], .01)
        blank = np.zeros_like(frame)
        for a, b in ((frame, blank), (blank, frame)):
            with self.assertRaises(ValueError):
                hold.wrist_lock(a, b)

    def test_from_empty_hands(self):
        record = json.loads((DATA / 'native-clear-20261214.json').read_bytes())
        self.assertEqual(record['model_context']['observation']['held_objects'], {})
        self.assertEqual(record['model_context']['observation']['step'], 0)
        stages = [(r['tool'], r['arguments']['stage']) for r in record['calls'] if r['tool'].startswith('execute')]
        self.assertEqual(stages, [(t, s) for t in ('execute_pick_hold','execute_box_move')
                                  for s in ('previewed','lifted')])
        self.assertTrue(record['end']['completed'])
        self.assertFalse(record['official_result']['success'])
        self.assertFalse(record['first_attempt']['end']['completed'])
        self.assertLess(record['if_left_in_place_mm']['hammer'], 0)
        self.assertEqual(record['held_steps'], 255)

    @unittest.skipUnless((LOGS/'02/end.json').is_file(), 'requires local native trial')
    def test_fixed_hand_command_cannot_be_replaced_with_measured_opening(self):
        orig = audit.rows

        def tamper(path):
            records = orig(path)
            if path.name == 'actions.jsonl':
                records[-1]['action']['left_ee_joint_state'] = [.105]
            return records

        with patch.object(audit, 'rows', side_effect=tamper):
            with self.assertRaisesRegex(ValueError, 'fixed grip changed'):
                audit.audit(LOGS / '02')
