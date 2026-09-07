import argparse
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import stitch


class StitchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.binary = self.root / "fake renderer"
        self.args = argparse.Namespace(input=self.root / "input space.OSV", output=self.root / "result.mp4",
                                       binary=self.binary, resources=self.root, frames=None,
                                       high_precision=False, encoder_speed_priority=False, overwrite=False)

    def renderer(self, body):
        self.binary.write_text("#!/usr/bin/env python3\nimport sys,time\nfrom pathlib import Path\n" + body)
        self.binary.chmod(0o755)

    def run_export(self):
        with contextlib.redirect_stdout(io.StringIO()):
            stitch.export(self.args)

    def test_complete_file_and_full_range(self):
        self.renderer("assert '--all-frames' in sys.argv\nassert '--backend' in sys.argv\nassert '--encoder-speed-priority' not in sys.argv\n"
                      "print('frame=1/2',flush=True)\nprint('frame=2/2',flush=True)\n"
                      "Path(sys.argv[2]).write_bytes(b'mp4')\n")
        self.run_export()
        self.assertEqual(self.args.output.read_bytes(), b"mp4")
        self.assertFalse(list(self.root.glob('.panostitch-*')))

    def test_explicit_encoder_speed_choice(self):
        self.args.encoder_speed_priority = True
        self.renderer("assert '--encoder-speed-priority' in sys.argv\nPath(sys.argv[2]).write_bytes(b'mp4')\n")
        self.run_export()
        self.assertEqual(self.args.output.read_bytes(), b"mp4")

    def test_failure_preserves_existing_output(self):
        self.args.output.write_bytes(b"original")
        self.args.overwrite = True
        self.renderer("Path(sys.argv[2]).write_bytes(b'partial')\nprint('frame=2/2')\nsys.exit(1)\n")
        with self.assertRaises(RuntimeError):
            self.run_export()
        self.assertEqual(self.args.output.read_bytes(), b"original")
        self.assertFalse(list(self.root.glob('.panostitch-*')))

    def test_no_clobber_on_output_race(self):
        self.args.output.write_bytes(b"other writer")
        self.renderer("Path(sys.argv[2]).write_bytes(b'mp4')\n")
        with self.assertRaises(FileExistsError):
            self.run_export()
        self.assertEqual(self.args.output.read_bytes(), b"other writer")

    def test_cancel_cleans_partial(self):
        self.renderer("Path(sys.argv[2]).write_bytes(b'partial')\ntime.sleep(30)\n")
        class Screen:
            def nodelay(self, value): pass
            def getch(self): return ord('q')
        with patch.object(stitch, 'draw'), patch.object(stitch.curses, 'curs_set'):
            with self.assertRaises(KeyboardInterrupt):
                stitch.export(self.args, Screen())
        self.assertFalse(self.args.output.exists())
        self.assertFalse(list(self.root.glob('.panostitch-*')))

    def test_final_frame_still_waits_for_mux(self):
        state = stitch.Progress()
        state.consume('frame=2/2 pts=1000/50000')
        self.assertEqual(state.done, 2)
        self.assertEqual(state.stage, '正在完成编码和封装')
        self.assertNotIn('\x1b', stitch.safe_text('file\x1b[2J'))


if __name__ == '__main__':
    unittest.main()
