import assert from "node:assert/strict";
import test from "node:test";
import { clampFov, clampPitch, formatTime, wrapYaw } from "../src/lib/viewMath.ts";

test("yaw 始终环绕到 [-180, 180)", () => {
  assert.equal(wrapYaw(181), -179);
  assert.equal(wrapYaw(-181), 179);
  assert.equal(wrapYaw(540), -180);
});

test("pitch 和 FOV 不越过交互边界", () => {
  assert.equal(clampPitch(100), 85);
  assert.equal(clampPitch(-100), -85);
  assert.equal(clampFov(10), 30);
  assert.equal(clampFov(120), 100);
});

test("播放时间按视频长度格式化", () => {
  assert.equal(formatTime(Number.NaN), "00:00");
  assert.equal(formatTime(18.9), "00:18");
  assert.equal(formatTime(146.2), "02:26");
  assert.equal(formatTime(3661), "1:01:01");
});
