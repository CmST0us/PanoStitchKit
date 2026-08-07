import "./styles.css";
import { assessSdkHevcDecoding, isLikelyVideo, mediaErrorMessage } from "./lib/media";
import { formatTime } from "./lib/viewMath";
import { PanoramaRenderer } from "./panoramaRenderer";

function requiredElement<T extends Element>(selector: string): T {
  const element = document.querySelector<T>(selector);
  if (!element) {
    throw new Error(`缺少播放器元素：${selector}`);
  }
  return element;
}

const player = requiredElement<HTMLElement>("#player");
const viewport = requiredElement<HTMLElement>("#viewport");
const canvasHost = requiredElement<HTMLElement>("#canvas-host");
const video = requiredElement<HTMLVideoElement>("#source-video");
const fileInput = requiredElement<HTMLInputElement>("#file-input");
const playButton = requiredElement<HTMLButtonElement>("#play-button");
const seekInput = requiredElement<HTMLInputElement>("#seek-input");
const timeLabel = requiredElement<HTMLElement>("#time-label");
const volumeButton = requiredElement<HTMLButtonElement>("#volume-button");
const projectionButton = requiredElement<HTMLButtonElement>("#projection-button");
const projectionLabel = requiredElement<HTMLElement>("#projection-button span");
const resetButton = requiredElement<HTMLButtonElement>("#reset-button");
const fullscreenButton = requiredElement<HTMLButtonElement>("#fullscreen-button");
const notice = requiredElement<HTMLElement>("#notice");
const videoLabel = requiredElement<HTMLElement>("#video-label");
const dropOverlay = requiredElement<HTMLElement>("#drop-overlay");
const openTriggers = document.querySelectorAll<HTMLButtonElement>(".open-trigger");

let panorama: PanoramaRenderer;
let objectUrl: string | null = null;
let loadAbortController: AbortController | null = null;
let sourceGeneration = 0;
let noticeTimer: number | null = null;
let dragDepth = 0;
let flatProjection = false;
let droppedFrameWarningShown = false;
let isScrubbing = false;

function setControlsEnabled(enabled: boolean): void {
  playButton.disabled = !enabled;
  seekInput.disabled = !enabled;
  volumeButton.disabled = !enabled;
  projectionButton.disabled = !enabled;
  resetButton.disabled = !enabled;
}

function setBusy(busy: boolean): void {
  viewport.setAttribute("aria-busy", String(busy));
}

function showNotice(message: string, kind: "info" | "warning" | "error" = "info", persistent = false): void {
  if (noticeTimer !== null) {
    window.clearTimeout(noticeTimer);
    noticeTimer = null;
  }
  notice.textContent = message;
  notice.dataset.kind = kind;
  notice.setAttribute("role", kind === "error" ? "alert" : "status");
  notice.setAttribute("aria-live", kind === "error" ? "assertive" : "polite");
  notice.classList.add("is-visible");
  if (!persistent) {
    noticeTimer = window.setTimeout(() => {
      notice.classList.remove("is-visible");
      noticeTimer = null;
    }, kind === "error" ? 7000 : 4500);
  }
}

function updateTime(): void {
  const duration = Number.isFinite(video.duration) ? video.duration : 0;
  const scrubTime = Number(seekInput.value);
  const current = isScrubbing && Number.isFinite(scrubTime)
    ? scrubTime
    : Number.isFinite(video.currentTime)
      ? video.currentTime
      : 0;
  timeLabel.textContent = `${formatTime(current)} / ${formatTime(duration)}`;
  seekInput.setAttribute("aria-valuetext", `${formatTime(current)} / ${formatTime(duration)}`);
  if (!isScrubbing) {
    seekInput.value = String(current);
  }
  const progress = duration > 0 ? Math.min(100, Math.max(0, (current / duration) * 100)) : 0;
  seekInput.style.setProperty("--seek-progress", `${progress}%`);
}

function updatePlaybackState(): void {
  const playing = !video.paused && !video.ended;
  player.classList.toggle("is-playing", playing);
  playButton.setAttribute("aria-label", playing ? "暂停" : "播放");
}

function checkPlaybackQuality(): void {
  if (droppedFrameWarningShown || video.paused || typeof video.getVideoPlaybackQuality !== "function") {
    return;
  }
  const quality = video.getVideoPlaybackQuality();
  if (quality.totalVideoFrames >= 120 && quality.droppedVideoFrames / quality.totalVideoFrames > 0.08) {
    droppedFrameWarningShown = true;
    showNotice("检测到较多丢帧；可关闭其他 GPU 任务，或改用分辨率较低的预览代理。", "warning");
  }
}

function commitSeek(): void {
  if (!isScrubbing) {
    return;
  }
  const nextTime = Number(seekInput.value);
  isScrubbing = false;
  if (Number.isFinite(nextTime)) {
    video.currentTime = nextTime;
  }
  updateTime();
}

function updateVolumeState(): void {
  const muted = video.muted || video.volume === 0;
  player.classList.toggle("is-muted", muted);
  volumeButton.setAttribute("aria-label", muted ? "取消静音" : "静音");
  volumeButton.title = muted ? "取消静音" : "静音";
}

async function togglePlayback(): Promise<void> {
  const state = player.dataset.state;
  if (state === "empty" || state === "error") {
    fileInput.click();
    return;
  }
  if (state !== "ready" || !video.currentSrc) {
    return;
  }

  if (!video.paused && !video.ended) {
    video.pause();
    updatePlaybackState();
    return;
  }

  try {
    await video.play();
    updatePlaybackState();
  } catch {
    showNotice("浏览器阻止了播放，请再次点击播放按钮。", "warning");
  }
}

function releaseCurrentSource(): void {
  loadAbortController?.abort();
  loadAbortController = null;
  video.pause();
  panorama.detachVideo();
  video.removeAttribute("src");
  video.load();
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }
  seekInput.max = "0";
  seekInput.value = "0";
  isScrubbing = false;
  updateTime();
  updatePlaybackState();
  setControlsEnabled(false);
}

function failCurrentSource(message: string): void {
  sourceGeneration += 1;
  releaseCurrentSource();
  setBusy(false);
  player.dataset.state = "error";
  setProjectionMode(false);
  showNotice(message, "error", true);
}

function setProjectionMode(flat: boolean): void {
  flatProjection = flat;
  player.classList.toggle("is-flat", flat);
  panorama.setRenderingEnabled(!flat);
  projectionLabel.textContent = "经纬图";
  projectionButton.setAttribute("aria-pressed", String(flat));
  projectionButton.title = flat ? "返回可拖拽全景视角" : "经纬图平面预览";
  resetButton.disabled = flat || player.dataset.state !== "ready";

  if (flat) {
    viewport.setAttribute("aria-label", "经纬图平面视频预览。");
    viewport.removeAttribute("aria-describedby");
    viewport.removeAttribute("aria-keyshortcuts");
  } else if (player.dataset.state === "ready") {
    viewport.setAttribute("aria-label", "360 度全景视频视口。拖动环视，滚轮缩放。");
    viewport.setAttribute("aria-describedby", "keyboard-help");
    viewport.setAttribute("aria-keyshortcuts", "ArrowLeft ArrowRight ArrowUp ArrowDown Home");
  } else {
    viewport.setAttribute("aria-label", "全景视频播放器。请打开视频。");
    viewport.removeAttribute("aria-describedby");
    viewport.removeAttribute("aria-keyshortcuts");
  }
}

async function loadVideoFile(file: File): Promise<void> {
  if (!isLikelyVideo(file)) {
    showNotice("请选择 MP4、MOV、M4V 或 WebM 视频文件。", "error");
    return;
  }

  const generation = ++sourceGeneration;
  releaseCurrentSource();
  player.dataset.state = "loading";
  setBusy(true);
  setProjectionMode(false);
  projectionButton.setAttribute("aria-label", "经纬图平面预览");
  droppedFrameWarningShown = false;
  videoLabel.textContent = file.name;
  objectUrl = URL.createObjectURL(file);
  const expectedUrl = objectUrl;
  const loadController = new AbortController();
  loadAbortController = loadController;
  video.src = expectedUrl;
  video.load();
  showNotice("正在读取视频信息…", "info", true);

  try {
    await new Promise<void>((resolve, reject) => {
      const cleanup = (): void => {
        video.removeEventListener("loadeddata", onLoadedData);
        video.removeEventListener("error", onError);
        loadController.signal.removeEventListener("abort", onAbort);
      };
      const onLoadedData = (): void => {
        if (video.currentSrc !== expectedUrl || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
          return;
        }
        cleanup();
        resolve();
      };
      const onError = (): void => {
        if (video.currentSrc && video.currentSrc !== expectedUrl) {
          return;
        }
        cleanup();
        reject(video.error);
      };
      const onAbort = (): void => {
        cleanup();
        reject(new DOMException("视频加载已替换", "AbortError"));
      };
      video.addEventListener("loadeddata", onLoadedData);
      video.addEventListener("error", onError);
      loadController.signal.addEventListener("abort", onAbort, { once: true });
    });
  } catch {
    if (loadController.signal.aborted || generation !== sourceGeneration) {
      return;
    }
    const message = mediaErrorMessage(video.error, video.canPlayType('video/mp4; codecs="hvc1"'));
    failCurrentSource(message);
    return;
  }

  if (generation !== sourceGeneration) {
    return;
  }
  if (loadAbortController === loadController) {
    loadAbortController = null;
  }

  const { videoWidth: width, videoHeight: height } = video;
  if (!width || !height) {
    failCurrentSource("无法读取视频尺寸，请确认文件有效。");
    return;
  }

  if (!panorama.supportsTexture(width, height)) {
    failCurrentSource(
      `视频为 ${width}×${height}，但当前显卡纹理上限为 ${panorama.maxTextureSize}×${panorama.maxTextureSize}。`,
    );
    return;
  }

  panorama.attachVideo(video);
  panorama.resetView();
  player.dataset.state = "ready";
  setBusy(false);
  setProjectionMode(false);
  setControlsEnabled(true);
  seekInput.max = String(Number.isFinite(video.duration) ? video.duration : 0);
  seekInput.value = "0";
  updateTime();
  updatePlaybackState();
  viewport.focus({ preventScroll: true });

  const ratio = width / height;
  if (Math.abs(ratio - 2) > 0.03) {
    showNotice(`视频尺寸为 ${width}×${height}，不是标准 2:1 经纬图，画面可能产生变形。`, "warning");
    return;
  }

  const likelySdkHevcOutput = width >= 7000 && height >= 3500;
  const capability = likelySdkHevcOutput ? await assessSdkHevcDecoding(video, width, height) : null;
  if (generation !== sourceGeneration) {
    return;
  }
  if (capability && (capability.supported === false || capability.smooth === false)) {
    showNotice("浏览器认为 SDK 的 8K HEVC 参数可能无法流畅解码；仍可继续尝试播放。", "warning");
  } else {
    showNotice(`已加载 ${width}×${height} 经纬图视频。`, "info");
  }
}

function toggleProjection(): void {
  if (!video.currentSrc) {
    return;
  }
  setProjectionMode(!flatProjection);
}

async function toggleFullscreen(): Promise<void> {
  try {
    if (document.fullscreenElement) {
      await document.exitFullscreen();
    } else {
      await player.requestFullscreen();
    }
  } catch {
    showNotice("当前浏览器无法进入全屏。", "warning");
  }
}

function updateFullscreenState(): void {
  const fullscreen = document.fullscreenElement === player;
  player.classList.toggle("is-fullscreen", fullscreen);
  fullscreenButton.setAttribute("aria-label", fullscreen ? "退出全屏" : "进入全屏");
  fullscreenButton.title = fullscreen ? "退出全屏" : "全屏";
}

function handleKeyboard(event: KeyboardEvent): void {
  const target = event.target as HTMLElement | null;
  if (target?.matches("input, button") || event.metaKey || event.ctrlKey || event.altKey) {
    return;
  }
  if (event.repeat && ["Space", "KeyM", "KeyF"].includes(event.code)) {
    return;
  }
  const viewControlsEnabled = player.dataset.state === "ready" && !flatProjection;

  switch (event.code) {
    case "Space":
      event.preventDefault();
      void togglePlayback();
      break;
    case "ArrowLeft":
      if (!viewControlsEnabled) return;
      event.preventDefault();
      panorama.adjustView(4, 0);
      break;
    case "ArrowRight":
      if (!viewControlsEnabled) return;
      event.preventDefault();
      panorama.adjustView(-4, 0);
      break;
    case "ArrowUp":
      if (!viewControlsEnabled) return;
      event.preventDefault();
      panorama.adjustView(0, 4);
      break;
    case "ArrowDown":
      if (!viewControlsEnabled) return;
      event.preventDefault();
      panorama.adjustView(0, -4);
      break;
    case "Equal":
    case "NumpadAdd":
      if (!viewControlsEnabled) return;
      event.preventDefault();
      panorama.adjustFov(-4);
      break;
    case "Minus":
    case "NumpadSubtract":
      if (!viewControlsEnabled) return;
      event.preventDefault();
      panorama.adjustFov(4);
      break;
    case "Home":
      if (!viewControlsEnabled) return;
      event.preventDefault();
      panorama.resetView();
      break;
    case "KeyM":
      if (player.dataset.state !== "ready") return;
      video.muted = !video.muted;
      updateVolumeState();
      break;
    case "KeyF":
      void toggleFullscreen();
      break;
  }
}

try {
  panorama = new PanoramaRenderer(canvasHost, (message, kind) => {
    showNotice(message, kind, kind === "error");
  });
} catch (error) {
  player.dataset.state = "error";
  const message = error instanceof Error ? error.message : "播放器初始化失败。";
  showNotice(message, "error", true);
  throw error;
}

setControlsEnabled(false);
updateVolumeState();

for (const trigger of openTriggers) {
  trigger.addEventListener("click", () => fileInput.click());
}

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file) {
    void loadVideoFile(file);
  }
  fileInput.value = "";
});

playButton.addEventListener("click", () => void togglePlayback());
volumeButton.addEventListener("click", () => {
  video.muted = !video.muted;
  updateVolumeState();
});
projectionButton.addEventListener("click", toggleProjection);
resetButton.addEventListener("click", () => panorama.resetView());
fullscreenButton.addEventListener("click", () => void toggleFullscreen());

seekInput.addEventListener("input", () => {
  isScrubbing = true;
  updateTime();
});
seekInput.addEventListener("change", commitSeek);
seekInput.addEventListener("pointerup", commitSeek);
seekInput.addEventListener("pointercancel", commitSeek);
seekInput.addEventListener("blur", commitSeek);

video.addEventListener("play", updatePlaybackState);
video.addEventListener("pause", updatePlaybackState);
video.addEventListener("ended", updatePlaybackState);
video.addEventListener("timeupdate", () => {
  updateTime();
  checkPlaybackQuality();
});
video.addEventListener("durationchange", () => {
  seekInput.max = String(Number.isFinite(video.duration) ? video.duration : 0);
  updateTime();
});
video.addEventListener("volumechange", updateVolumeState);
video.addEventListener("error", () => {
  if (!video.currentSrc || player.dataset.state === "loading") {
    return;
  }
  const message = mediaErrorMessage(video.error, video.canPlayType('video/mp4; codecs="hvc1"'));
  failCurrentSource(message);
});
document.addEventListener("keydown", handleKeyboard);
document.addEventListener("fullscreenchange", updateFullscreenState);

player.addEventListener("dragenter", (event) => {
  event.preventDefault();
  dragDepth += 1;
  dropOverlay.classList.add("is-visible");
});
player.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (event.dataTransfer) {
    event.dataTransfer.dropEffect = "copy";
  }
});
player.addEventListener("dragleave", (event) => {
  event.preventDefault();
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) {
    dropOverlay.classList.remove("is-visible");
  }
});
player.addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  dropOverlay.classList.remove("is-visible");
  const file = event.dataTransfer?.files[0];
  if (file) {
    void loadVideoFile(file);
  }
});

window.addEventListener("beforeunload", () => {
  sourceGeneration += 1;
  releaseCurrentSource();
  panorama.dispose();
});
