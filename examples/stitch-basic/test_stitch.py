import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('basic_stitch', Path(__file__).with_name('stitch.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class ProbeTests(unittest.TestCase):
    def streams(self, **updates):
        first = dict(width=3840, height=3840, avg_frame_rate='50/1', nb_frames='455')
        second = dict(first, **updates)
        return json.dumps({'streams': [first, second]})

    def test_two_eyes(self):
        with patch.object(module.subprocess, 'check_output', return_value=self.streams()) as call:
            self.assertEqual(module.probe(Path('test.OSV')), ('50', 455))
            self.assertIn('V', call.call_args.args[0])  # Exclude attached cover image.

    def test_reject_unequal_frames(self):
        with patch.object(module.subprocess, 'check_output', return_value=self.streams(nb_frames='454')):
            with self.assertRaises(ValueError): module.probe(Path('test.OSV'))

    def test_reject_mismatched_rates(self):
        with patch.object(module.subprocess, 'check_output', return_value=self.streams(avg_frame_rate='25/1')):
            with self.assertRaises(ValueError): module.probe(Path('test.OSV'))

    def test_reject_dimensions(self):
        with patch.object(module.subprocess, 'check_output', return_value=self.streams(width=1920)):
            with self.assertRaises(ValueError): module.probe(Path('test.OSV'))

    def test_counts_when_container_omits_count(self):
        counts = json.dumps({'streams': [{'nb_read_frames': '455'}, {'nb_read_frames': '455'}]})
        with patch.object(module.subprocess, 'check_output', side_effect=[self.streams(nb_frames=None), counts]):
            self.assertEqual(module.probe(Path('test.OSV')), ('50', 455))

if __name__ == '__main__': unittest.main()
