"""Exercise scratch cleanup through real child exits, signals and timeouts."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import benchmark_export


class BenchmarkCleanupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.probe = self.root / 'fake ffprobe'
        self.probe.write_text(f'#!{sys.executable}\n'
                              'print(\'{"streams":[{"width":4,"height":2,"nb_frames":"1",'
                              '"r_frame_rate":"50/1"}]}\')\n')
        self.probe.chmod(0o755)

    def start(self, body, *options):
        command = [sys.executable, str(Path(benchmark_export.__file__)),
                   '--label', 'cleanup', '--results-dir', str(self.root / 'records'),
                   '--ffprobe', str(self.probe), *options, '--', sys.executable,
                   '-c', 'import sys,time\nfrom pathlib import Path\n'
                   "Path(sys.argv[1]).write_bytes(b'partial')\n"
                   "Path(sys.argv[1] + '.child.log').write_text('stage=initializing\\n')\n"
                   + body, '{output}']
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        self.addCleanup(benchmark_export.stop_process, process)
        self.addCleanup(process.stdout.close)
        return process

    def finish(self, process, code, status):
        output, _ = process.communicate(timeout=10)
        self.assertEqual(process.returncode, code, output)
        reports = list((self.root / 'records').glob('*/result.json'))
        self.assertEqual(len(reports), 1)
        result = json.loads(reports[0].read_text())
        self.assertEqual(result['status'], status)
        self.assertTrue(result['temporary_files_removed'])
        self.assertFalse(list((self.root / 'records').rglob('.work-*')))
        self.assertFalse(list((self.root / 'records').rglob('*.mp4')))
        self.assertTrue((reports[0].parent / 'export.log').exists())
        self.assertEqual(len(result['child_logs']['files']), 1)
        child_log = result['child_logs']['files'][0]
        self.assertFalse(child_log['truncated_to_tail'])
        self.assertEqual((reports[0].parent / child_log['file']).read_text(),
                         'stage=initializing\n')

    def test_child_log_limits_and_special_files(self):
        work = self.root / 'work'
        records = self.root / 'diagnostics'
        work.mkdir()
        records.mkdir()
        for index in range(5):
            (work / f'output.mp4.{index}.log').write_bytes(b'x' * (300 * 1024) + b'end')
        outside = self.root / 'outside.log'
        outside.write_text('do not copy')
        (work / 'output.mp4.symlink.log').symlink_to(outside)
        (work / 'output.mp4.directory.log').mkdir()
        os.mkfifo(work / 'output.mp4.fifo.log')
        result = benchmark_export.preserve_child_logs(work, records)
        self.assertEqual(len(result['files']), 4)
        self.assertEqual(result['skipped_by_count_limit'], 1)
        self.assertEqual(sum(p.stat().st_size for p in records.iterdir()), 1024 * 1024)
        for entry in result['files']:
            self.assertTrue(entry['truncated_to_tail'])
            self.assertEqual(entry['original_bytes'], 300 * 1024 + 3)
            self.assertEqual((records / entry['file']).read_bytes()[-3:], b'end')
        self.assertEqual(outside.read_text(), 'do not copy')

    def test_success(self):
        self.finish(self.start(''), 0, 'passed')

    def test_export_failure(self):
        self.finish(self.start('sys.exit(7)'), 1, 'failed')

    def test_validation_failure(self):
        self.finish(self.start('', '--expected-width', '8'), 1, 'failed')

    def test_timeout(self):
        self.finish(self.start('time.sleep(60)', '--timeout', '0.1'), 1, 'failed')

    def test_wait_export_restores_alarm_on_timeout(self):
        process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],
                                   start_new_session=True)
        self.addCleanup(benchmark_export.stop_process, process)
        handler = lambda signum, frame: None
        previous = signal.signal(signal.SIGALRM, handler)
        try:
            with self.assertRaises(subprocess.TimeoutExpired):
                benchmark_export.wait_export(process, 0.01)
            self.assertIs(signal.getsignal(signal.SIGALRM), handler)
            self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0.0, 0.0))
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)

    def test_wait_export_preserves_existing_timer(self):
        process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],
                                   start_new_session=True)
        self.addCleanup(benchmark_export.stop_process, process)
        handler = lambda signum, frame: None
        previous = signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, 10)
        try:
            with self.assertRaisesRegex(RuntimeError, 'existing alarm timer'):
                benchmark_export.wait_export(process, 0.01)
            self.assertIs(signal.getsignal(signal.SIGALRM), handler)
            self.assertGreater(signal.getitimer(signal.ITIMER_REAL)[0], 0)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)

    def test_sigterm(self):
        ready = self.root / 'ready'
        process = self.start(f'Path({str(ready)!r}).touch()\ntime.sleep(60)')
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(ready.exists())
        process.send_signal(signal.SIGTERM)
        self.finish(process, 130, 'interrupted')

    def test_exited_exporter_helper_is_stopped(self):
        ready = self.root / 'helper.pid'
        child = ("import os,signal,time; from pathlib import Path; "
                 "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                 f"Path({str(ready)+'.pending'!r}).write_text(str(os.getpid())); "
                 f"os.replace({str(ready)+'.pending'!r}, {str(ready)!r}); time.sleep(60)")
        process = self.start('import subprocess\n'
                             f'subprocess.Popen([sys.executable, "-c", {child!r}])\n'
                             f'while not Path({str(ready)!r}).exists(): time.sleep(0.01)')
        pid = None
        try:
            self.finish(process, 0, 'passed')
            pid = int(ready.read_text())
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                state = subprocess.run(['ps', '-o', 'stat=', '-p', str(pid)],
                                       capture_output=True, text=True, check=False).stdout.strip()
                if not state or state.startswith('Z'):
                    return
                time.sleep(0.01)
            self.fail('helper still running after temporary file cleanup')
        finally:
            if pid is None and ready.exists():
                pid = int(ready.read_text())
            if pid is not None:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


if __name__ == '__main__':
    unittest.main()
