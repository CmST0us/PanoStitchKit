#!/usr/bin/env python3
"""Terminal front end for PanoStitchKit's native OSV export pipeline."""
import argparse
from collections import deque
import curses
from dataclasses import dataclass, field
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
FRAME = re.compile(r"^frame=(\d+)/(\d+)\b")


@dataclass
class Progress:
    done: int = 0
    total: int = 0
    stage: str = "正在启动"
    started: float = field(default_factory=time.monotonic)
    first_frame: float = 0
    logs: deque = field(default_factory=lambda: deque(maxlen=5))

    def consume(self, line):
        self.logs.append(line.rstrip())
        match = FRAME.match(line)
        if match:
            done, total = map(int, match.groups())
            if total > 0 and 0 <= done <= total:
                self.done, self.total = done, total
                if not self.first_frame:
                    self.first_frame = time.monotonic()
                self.stage = "拼接与增稳" if done < total else "正在完成编码和封装"
        elif line.startswith("stage=counting_frames"):
            self.stage = "正在统计完整视频帧数"
        elif line.startswith("stage=initializing total="):
            self.total = int(line.strip().split("=")[-1])
            self.stage = "正在初始化模型与硬件"

    def summary(self):
        elapsed = time.monotonic() - self.started
        rate = (self.done - 1) / max(time.monotonic() - self.first_frame, 0.001) if self.done > 1 else 0
        eta = f"{(self.total-self.done)/rate:.0f}s" if rate else "计算中"
        percent = 100 * self.done / self.total if self.total else 0
        return f"{percent:5.1f}%  {self.done}/{self.total or '?'} 帧  {rate:.2f} fps  已用 {elapsed:.0f}s  剩余 {eta}"


def safe_text(text):
    # Never replay terminal control sequences from filenames or child logs.
    return "".join(ch if ch.isprintable() else " " for ch in str(text))


def draw(screen, state, args):
    screen.erase()
    height, width = screen.getmaxyx()
    bar_width = max(1, min(54, width - 4))
    filled = int(bar_width * state.done / state.total) if state.total else 0
    lines = ["PanoStitchKit · 全景拼接", "", f"输入  {args.input}",
             f"输出  {args.output}", f"模式  {'高精度 NN' if args.high_precision else '普通 NN'} + 增稳",
             "", state.stage, "[" + "#" * filled + "-" * (bar_width-filled) + "]",
             state.summary(), "", "q / Esc / Ctrl-C 取消", "", "完成后输出 MP4；详细日志另存为文件。"]
    for row, line in enumerate(lines[:max(0, height - 1)]):
        try:
            screen.addnstr(row, 0, safe_text(line), max(0, width - 1))
        except curses.error:
            pass  # Resizes and double-width characters can reach the border.
    screen.refresh()


def stop_child(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def export(args, screen=None):
    state = Progress()
    if screen is not None:
        screen.nodelay(True)
        try:
            curses.curs_set(0)
        except curses.error:
            pass
    # Isolate every partial file. Final output is published only after exit 0.
    with tempfile.TemporaryDirectory(prefix=".panostitch-", dir=args.output.parent) as work:
        partial = Path(work) / "panorama.mp4"
        command = [str(args.binary), str(args.input), str(partial), "--backend", "source",
                   "--resources", str(args.resources), "--progress-every", "1"]
        command += ["--frames", str(args.frames)] if args.frames else ["--all-frames"]
        if args.encoder_speed_priority:
            command.append("--encoder-speed-priority")
        if args.high_precision:
            command.append("--high-precision")
        messages = queue.Queue(maxsize=256)
        ended = threading.Event()
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix=args.output.name + ".",
                                         suffix=".log", dir=args.output.parent, delete=False) as log:
            args.log = Path(log.name)
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace", start_new_session=True)

            def read_output():
                try:
                    for line in process.stdout:
                        log.write(line)
                        log.flush()
                        # Keep consuming even during a resize or slow terminal.
                        try:
                            messages.put_nowait(line)
                        except queue.Full:
                            try:
                                messages.get_nowait()
                            except queue.Empty:
                                pass
                            messages.put_nowait(line)
                finally:
                    ended.set()

            reader = threading.Thread(target=read_output, daemon=True)
            reader.start()
            cancelled = False
            try:
                while not ended.is_set() or not messages.empty() or process.poll() is None:
                    try:
                        line = messages.get(timeout=0.1)
                        state.consume(line)
                        if screen is None and (FRAME.match(line) or line.startswith("stage=")):
                            print(safe_text(state.stage + "  " + state.summary()), flush=True)
                    except queue.Empty:
                        pass
                    if screen is not None:
                        draw(screen, state, args)
                        if screen.getch() in (ord('q'), ord('Q'), 27, 3):
                            cancelled = True
                            break
            except KeyboardInterrupt:
                cancelled = True
            finally:
                stop_child(process)
                reader.join()
                process.stdout.close()
            if cancelled:
                raise KeyboardInterrupt
            if process.returncode != 0:
                raise RuntimeError(f"拼接失败（退出码 {process.returncode}）。日志：{args.log}\n" +
                                   "\n".join(safe_text(line) for line in state.logs))
        if not partial.is_file() or partial.stat().st_size == 0:
            raise RuntimeError("拼接程序未生成有效输出文件")
        if args.overwrite:
            os.replace(partial, args.output)
        else:
            # Atomic no-clobber publication, including races with other writers.
            os.link(partial, args.output)
            partial.unlink()


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("必须大于 0")
    return number


def arguments(argv=None):
    parser = argparse.ArgumentParser(description="OQ101 OSV → 8K Main10 全景 MP4（带增稳）")
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/sdk/pano_stitch_dji_osv_main10")
    parser.add_argument("--resources", type=Path, default=ROOT / "resources/dji-studio/1.2.11-build28782")
    parser.add_argument("--high-precision", action="store_true")
    parser.add_argument("--encoder-speed-priority", action="store_true", help="显式启用编码速度优先；可能改变压缩画质，拼接算法和分辨率不变")
    parser.add_argument("--frames", type=positive, help="仅导出前 N 帧；默认完整视频")
    parser.add_argument("--overwrite", action="store_true", help="成功后替换已有输出")
    parser.add_argument("--no-tui", action="store_true", help="文本进度，适用于重定向或 CI")
    args = parser.parse_args(argv)
    for name, label in [("input", "输入 OSV 文件"), ("output", "输出 MP4 文件")]:
        if getattr(args, name) is None:
            if not sys.stdin.isatty():
                parser.error(f"请指定 {name} 路径")
            value = input(label + "：").strip()
            if not value:
                parser.error("路径不能为空")
            setattr(args, name, Path(value))
    for name in ("input", "binary", "resources"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.output = args.output.expanduser().absolute()
    if not args.input.is_file():
        parser.error("输入文件不存在")
    if not args.binary.is_file() or not os.access(args.binary, os.X_OK):
        parser.error("未找到可执行的原生拼接程序；先构建或使用 --binary 指定")
    if not (args.resources / "SHA256SUMS").is_file():
        parser.error("资源目录缺少 SHA256SUMS；使用 --resources 指定 1.2.11 数据包")
    if not args.output.parent.is_dir():
        parser.error("输出目录不存在")
    if args.output.suffix.lower() != ".mp4":
        parser.error("输出文件扩展名必须为 .mp4")
    if args.output.resolve() == args.input or (args.output.exists() and os.path.samefile(args.input, args.output)):
        parser.error("输入和输出不能指向同一文件")
    if args.output.is_symlink() or args.output.is_dir():
        parser.error("输出不能是符号链接或目录")
    if args.output.exists() and not args.overwrite:
        parser.error("输出已存在；使用新文件名或显式 --overwrite")
    return args


def main():
    args = None
    try:
        args = arguments()
        if not args.no_tui and sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM", "dumb") != "dumb":
            curses.wrapper(lambda screen: export(args, screen))
        else:
            export(args)
        print(f"拼接完成：{args.output}\n日志：{args.log}")
        return 0
    except KeyboardInterrupt:
        print("已取消，目标文件未写入。", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, curses.error) as error:
        print("\n".join(safe_text(line) for line in str(error).splitlines()), file=sys.stderr)
        if args is not None and hasattr(args, "log"):
            print(f"日志：{args.log}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
