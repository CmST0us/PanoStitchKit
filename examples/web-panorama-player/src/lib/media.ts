export const SDK_HEVC_MIME = 'video/mp4; codecs="hvc1.2.4.L180.B0"';

export interface DecodingAssessment {
  declaredSupport: CanPlayTypeResult;
  supported?: boolean;
  smooth?: boolean;
  powerEfficient?: boolean;
}

export async function assessSdkHevcDecoding(
  video: HTMLVideoElement,
  width: number,
  height: number,
  frameRate = 30000 / 1001,
  bitrate = 134_000_000,
): Promise<DecodingAssessment> {
  const declaredSupport = video.canPlayType(SDK_HEVC_MIME);
  const assessment: DecodingAssessment = { declaredSupport };

  if (!navigator.mediaCapabilities?.decodingInfo) {
    return assessment;
  }

  try {
    const info = await navigator.mediaCapabilities.decodingInfo({
      type: "file",
      video: {
        contentType: SDK_HEVC_MIME,
        width,
        height,
        bitrate,
        framerate: frameRate,
      },
    });
    assessment.supported = info.supported;
    assessment.smooth = info.smooth;
    assessment.powerEfficient = info.powerEfficient;
  } catch {
    // 部分浏览器会拒绝其尚未识别的 codec 字符串；实际加载结果仍是最终依据。
  }

  return assessment;
}

export function mediaErrorMessage(error: MediaError | null, declaresHevc: CanPlayTypeResult): string {
  if (!error) {
    return "视频加载失败，请确认文件完整且当前浏览器支持其编码。";
  }

  switch (error.code) {
    case MediaError.MEDIA_ERR_ABORTED:
      return "视频加载已中止。";
    case MediaError.MEDIA_ERR_NETWORK:
      return "读取视频时发生错误，请重新选择文件。";
    case MediaError.MEDIA_ERR_DECODE:
      return "视频解码失败：文件可能损坏或当前浏览器不支持其编码；若为 SDK 的 8K HEVC Main10 输出，还需浏览器和硬件共同支持。";
    case MediaError.MEDIA_ERR_SRC_NOT_SUPPORTED:
      return declaresHevc
        ? "视频格式无法播放：文件可能损坏或编码不受支持。"
        : "视频格式不受支持或文件已损坏；若这是 SDK 的 hvc1/HEVC 输出，请换用支持该编码的浏览器或使用 H.264 预览代理。";
    default:
      return "视频加载失败，请确认文件完整且当前浏览器支持其编码。";
  }
}

export function isLikelyVideo(file: File): boolean {
  if (file.type.startsWith("video/")) {
    return true;
  }
  return /\.(mp4|mov|m4v|webm)$/i.test(file.name);
}
