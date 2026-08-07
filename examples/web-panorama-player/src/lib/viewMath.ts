export const MIN_PITCH = -85;
export const MAX_PITCH = 85;
export const MIN_FOV = 30;
export const MAX_FOV = 100;

export function clamp(value: number, minimum: number, maximum: number): number {
  return Math.min(maximum, Math.max(minimum, value));
}

export function wrapYaw(value: number): number {
  return ((value + 180) % 360 + 360) % 360 - 180;
}

export function clampPitch(value: number): number {
  return clamp(value, MIN_PITCH, MAX_PITCH);
}

export function clampFov(value: number): number {
  return clamp(value, MIN_FOV, MAX_FOV);
}

export function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) {
    return "00:00";
  }

  const rounded = Math.floor(seconds);
  const hours = Math.floor(rounded / 3600);
  const minutes = Math.floor((rounded % 3600) / 60);
  const remainingSeconds = rounded % 60;

  if (hours > 0) {
    return [hours, minutes, remainingSeconds]
      .map((part, index) => (index === 0 ? String(part) : String(part).padStart(2, "0")))
      .join(":");
  }

  return `${String(minutes).padStart(2, "0")}:${String(remainingSeconds).padStart(2, "0")}`;
}
