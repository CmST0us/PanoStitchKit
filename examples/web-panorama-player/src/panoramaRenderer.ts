import {
  LinearFilter,
  Mesh,
  MeshBasicMaterial,
  PerspectiveCamera,
  Scene,
  SphereGeometry,
  SRGBColorSpace,
  VideoTexture,
  WebGLRenderer,
} from "three";
import { clampFov, clampPitch, wrapYaw } from "./lib/viewMath";

interface PointerPosition {
  x: number;
  y: number;
}

export interface ViewState {
  yaw: number;
  pitch: number;
  fov: number;
}

type RendererStatusHandler = (message: string, kind: "info" | "error") => void;

export class PanoramaRenderer {
  readonly maxTextureSize: number;

  private readonly host: HTMLElement;
  private readonly renderer: WebGLRenderer;
  private readonly scene = new Scene();
  private readonly camera = new PerspectiveCamera(72, 1, 0.1, 100);
  private readonly geometry = new SphereGeometry(5, 64, 40);
  private readonly material = new MeshBasicMaterial({ color: 0xffffff });
  private readonly resizeObserver: ResizeObserver;
  private readonly pointers = new Map<number, PointerPosition>();
  private readonly abortController = new AbortController();
  private readonly onStatus?: RendererStatusHandler;

  private texture: VideoTexture | null = null;
  private video: HTMLVideoElement | null = null;
  private frameRequest: number | null = null;
  private fallbackFrameRequest: number | null = null;
  private renderRequest: number | null = null;
  private pinchDistance: number | null = null;
  private renderingEnabled = true;
  private viewState: ViewState = { yaw: 0, pitch: 0, fov: 72 };

  constructor(host: HTMLElement, onStatus?: RendererStatusHandler) {
    this.host = host;
    this.onStatus = onStatus;
    this.geometry.scale(-1, 1, 1);
    this.scene.add(new Mesh(this.geometry, this.material));
    this.camera.rotation.order = "YXZ";

    try {
      this.renderer = new WebGLRenderer({
        antialias: false,
        alpha: false,
        powerPreference: "high-performance",
      });
    } catch (error) {
      throw new Error("无法创建 WebGL2 渲染器，请确认浏览器已启用硬件加速。", { cause: error });
    }

    this.renderer.setClearColor(0x030507, 1);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    this.renderer.domElement.setAttribute("aria-hidden", "true");
    this.host.append(this.renderer.domElement);

    const context = this.renderer.getContext();
    this.maxTextureSize = context.getParameter(context.MAX_TEXTURE_SIZE) as number;

    const signal = this.abortController.signal;
    this.renderer.domElement.addEventListener("pointerdown", this.onPointerDown, { signal });
    this.renderer.domElement.addEventListener("pointermove", this.onPointerMove, { signal });
    this.renderer.domElement.addEventListener("pointerup", this.onPointerEnd, { signal });
    this.renderer.domElement.addEventListener("pointercancel", this.onPointerEnd, { signal });
    this.renderer.domElement.addEventListener("lostpointercapture", this.onPointerEnd, { signal });
    this.renderer.domElement.addEventListener("wheel", this.onWheel, { passive: false, signal });
    this.renderer.domElement.addEventListener("contextmenu", (event) => event.preventDefault(), { signal });
    this.renderer.domElement.addEventListener("webglcontextlost", this.onContextLost, { signal });
    this.renderer.domElement.addEventListener("webglcontextrestored", this.onContextRestored, { signal });

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(this.host);
    this.resize();
  }

  get state(): Readonly<ViewState> {
    return this.viewState;
  }

  supportsTexture(width: number, height: number): boolean {
    return width <= this.maxTextureSize && height <= this.maxTextureSize;
  }

  attachVideo(video: HTMLVideoElement): void {
    this.detachVideo();
    this.video = video;
    this.texture = new VideoTexture(video);
    this.texture.colorSpace = SRGBColorSpace;
    this.texture.minFilter = LinearFilter;
    this.texture.magFilter = LinearFilter;
    this.texture.generateMipmaps = false;
    this.material.map = this.texture;
    this.material.needsUpdate = true;

    video.addEventListener("play", this.startVideoFrames);
    video.addEventListener("pause", this.stopVideoFrames);
    video.addEventListener("ended", this.stopVideoFrames);
    video.addEventListener("seeking", this.invalidate);
    video.addEventListener("seeked", this.invalidate);
    if (!video.paused) {
      this.startVideoFrames();
    }
    this.invalidate();
  }

  detachVideo(): void {
    this.stopVideoFrames();
    if (this.video) {
      this.video.removeEventListener("play", this.startVideoFrames);
      this.video.removeEventListener("pause", this.stopVideoFrames);
      this.video.removeEventListener("ended", this.stopVideoFrames);
      this.video.removeEventListener("seeking", this.invalidate);
      this.video.removeEventListener("seeked", this.invalidate);
    }
    this.video = null;

    if (this.texture) {
      this.material.map = null;
      this.material.needsUpdate = true;
      this.texture.dispose();
      this.texture = null;
    }
    this.invalidate();
  }

  adjustView(yawDelta: number, pitchDelta: number): void {
    this.viewState = {
      ...this.viewState,
      yaw: wrapYaw(this.viewState.yaw + yawDelta),
      pitch: clampPitch(this.viewState.pitch + pitchDelta),
    };
    this.applyView();
  }

  adjustFov(delta: number): void {
    const nextFov = clampFov(this.viewState.fov + delta);
    if (nextFov === this.viewState.fov) {
      return;
    }
    this.viewState = { ...this.viewState, fov: nextFov };
    this.applyView();
  }

  resetView(): void {
    this.viewState = { yaw: 0, pitch: 0, fov: 72 };
    this.applyView();
  }

  setRenderingEnabled(enabled: boolean): void {
    if (this.renderingEnabled === enabled) {
      return;
    }
    this.renderingEnabled = enabled;
    if (enabled) {
      this.startVideoFrames();
      this.invalidate();
    } else {
      this.stopVideoFrames();
    }
  }

  dispose(): void {
    this.detachVideo();
    this.abortController.abort();
    this.resizeObserver.disconnect();
    if (this.renderRequest !== null) {
      cancelAnimationFrame(this.renderRequest);
    }
    this.geometry.dispose();
    this.material.dispose();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.renderer.domElement.remove();
  }

  private applyView(): void {
    this.camera.rotation.y = (this.viewState.yaw * Math.PI) / 180;
    this.camera.rotation.x = (this.viewState.pitch * Math.PI) / 180;
    this.camera.fov = this.viewState.fov;
    this.camera.updateProjectionMatrix();
    this.invalidate();
  }

  private resize(): void {
    const width = Math.max(1, this.host.clientWidth);
    const height = Math.max(1, this.host.clientHeight);
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.invalidate();
  }

  private readonly invalidate = (): void => {
    if (!this.renderingEnabled || this.renderRequest !== null) {
      return;
    }
    this.renderRequest = requestAnimationFrame(() => {
      this.renderRequest = null;
      this.renderer.render(this.scene, this.camera);
    });
  };

  private readonly startVideoFrames = (): void => {
    this.stopVideoFrames();
    if (!this.renderingEnabled || !this.video || this.video.paused || this.video.ended) {
      this.invalidate();
      return;
    }

    if (typeof this.video.requestVideoFrameCallback === "function") {
      const requestNext = (): void => {
        if (!this.video || this.video.paused || this.video.ended) {
          this.frameRequest = null;
          return;
        }
        this.frameRequest = this.video.requestVideoFrameCallback(() => {
          this.invalidate();
          requestNext();
        });
      };
      requestNext();
      return;
    }

    const renderFallback = (): void => {
      if (!this.video || this.video.paused || this.video.ended) {
        this.fallbackFrameRequest = null;
        return;
      }
      this.renderer.render(this.scene, this.camera);
      this.fallbackFrameRequest = requestAnimationFrame(renderFallback);
    };
    this.fallbackFrameRequest = requestAnimationFrame(renderFallback);
  };

  private readonly stopVideoFrames = (): void => {
    if (this.video && this.frameRequest !== null && typeof this.video.cancelVideoFrameCallback === "function") {
      this.video.cancelVideoFrameCallback(this.frameRequest);
    }
    this.frameRequest = null;
    if (this.fallbackFrameRequest !== null) {
      cancelAnimationFrame(this.fallbackFrameRequest);
    }
    this.fallbackFrameRequest = null;
    this.invalidate();
  };

  private readonly onPointerDown = (event: PointerEvent): void => {
    if (event.pointerType === "mouse" && event.button !== 0) {
      return;
    }
    this.renderer.domElement.setPointerCapture(event.pointerId);
    this.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    this.pinchDistance = this.getPinchDistance();
    this.host.classList.add("is-dragging");
  };

  private readonly onPointerMove = (event: PointerEvent): void => {
    const previous = this.pointers.get(event.pointerId);
    if (!previous) {
      return;
    }

    const pointerCount = this.pointers.size;
    this.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });

    if (pointerCount === 1) {
      const scale = 0.105 * (this.viewState.fov / 72);
      this.adjustView((event.clientX - previous.x) * scale, (event.clientY - previous.y) * scale);
      return;
    }

    if (pointerCount === 2) {
      const distance = this.getPinchDistance();
      if (distance !== null && this.pinchDistance !== null) {
        this.adjustFov((this.pinchDistance - distance) * 0.12);
      }
      this.pinchDistance = distance;
    }
  };

  private readonly onPointerEnd = (event: PointerEvent): void => {
    this.pointers.delete(event.pointerId);
    if (this.renderer.domElement.hasPointerCapture(event.pointerId)) {
      this.renderer.domElement.releasePointerCapture(event.pointerId);
    }
    this.pinchDistance = this.getPinchDistance();
    if (this.pointers.size === 0) {
      this.host.classList.remove("is-dragging");
    }
  };

  private readonly onWheel = (event: WheelEvent): void => {
    if (event.ctrlKey || event.metaKey) {
      return;
    }
    event.preventDefault();
    let deltaPixels = event.deltaY;
    if (event.deltaMode === WheelEvent.DOM_DELTA_LINE) {
      deltaPixels *= 16;
    } else if (event.deltaMode === WheelEvent.DOM_DELTA_PAGE) {
      deltaPixels *= Math.max(1, this.host.clientHeight);
    }
    const fovDelta = Math.min(8, Math.max(-8, deltaPixels * 0.035));
    this.adjustFov(fovDelta);
  };

  private readonly onContextLost = (event: Event): void => {
    event.preventDefault();
    this.stopVideoFrames();
    this.onStatus?.("WebGL 渲染上下文已丢失，播放器正在等待浏览器恢复。", "error");
  };

  private readonly onContextRestored = (): void => {
    this.onStatus?.("WebGL 渲染已恢复。", "info");
    this.startVideoFrames();
    this.invalidate();
  };

  private getPinchDistance(): number | null {
    if (this.pointers.size !== 2) {
      return null;
    }
    const [first, second] = [...this.pointers.values()];
    if (!first || !second) {
      return null;
    }
    return Math.hypot(second.x - first.x, second.y - first.y);
  }
}
