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
                      "assert '--serial' not in sys.argv\nassert '--no-ai-lookahead' not in sys.argv\nassert '--async-gpu' not in sys.argv\n"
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

    def test_linux_dma_mnn_options_preserve_paths(self):
        self.args.dma_buf = True
        self.args.mnn_model = self.root / "ordinary model.mnn"
        self.args.seam_width = 960
        self.renderer("assert '--dma-buf' in sys.argv\n"
                      "assert sys.argv[sys.argv.index('--mnn-model')+1].endswith('ordinary model.mnn')\n"
                      "assert sys.argv[sys.argv.index('--seam-width')+1] == '960'\n"
                      "Path(sys.argv[2]).write_bytes(b'mp4')\n")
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

    def test_dma_lookahead_diagnostics_remain_independent(self):
        for serial, no_lookahead in [(False, True), (True, False), (True, True)]:
            with self.subTest(serial=serial, no_ai_lookahead=no_lookahead):
                self.args.dma_buf = True
                self.args.serial = serial
                self.args.no_ai_lookahead = no_lookahead
                self.args.output = self.root / f"diagnostic-{serial}-{no_lookahead}.mp4"
                self.renderer("assert '--dma-buf' in sys.argv\n"
                              f"assert ('--serial' in sys.argv) == {serial}\n"
                              f"assert ('--no-ai-lookahead' in sys.argv) == {no_lookahead}\n"
                              "Path(sys.argv[2]).write_bytes(b'mp4')\n")
                self.run_export()
                self.assertEqual(self.args.output.read_bytes(), b"mp4")

    def test_rknn_model_is_passed_as_one_argument(self):
        self.args.dma_buf = True
        self.args.dma_input = "nv15"
        self.args.async_gpu = True
        self.args.rknn_model = self.root / "ordinary fp16.rknn"
        self.renderer("assert '--dma-buf' in sys.argv\n"
                      "assert '--async-gpu' in sys.argv\n"
                      "assert sys.argv[sys.argv.index('--dma-input')+1] == 'nv15'\n"
                      "assert '--mnn-model' not in sys.argv\n"
                      "assert sys.argv[sys.argv.index('--rknn-model')+1].endswith('ordinary fp16.rknn')\n"
                      "Path(sys.argv[2]).write_bytes(b'mp4')\n")
        self.run_export()
        self.assertEqual(self.args.output.read_bytes(), b"mp4")

    def test_int8_model_is_explicit_and_preserves_path(self):
        self.args.rknn_int8_model = self.root / "calibrated int8.rknn"
        self.renderer("assert '--rknn-model' not in sys.argv\n"
                      "assert sys.argv[sys.argv.index('--rknn-int8-model')+1].endswith('calibrated int8.rknn')\n"
                      "Path(sys.argv[2]).write_bytes(b'mp4')\n")
        self.run_export()
        self.assertEqual(self.args.output.read_bytes(), b"mp4")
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
