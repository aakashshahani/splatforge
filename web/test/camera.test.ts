import assert from "node:assert/strict";
import { test } from "node:test";
import { AdaptiveResolution } from "../src/adaptive.ts";
import {
  blendPose, cameraCenter, type CaptureCamera, fitFocal, focusPoint, lookRotation, type Pose, Tour, type Vec3, viewMatrix,
} from "../src/camera.ts";

const close = (a: ArrayLike<number>, b: ArrayLike<number>, tol = 1e-5) => {
  assert.equal(a.length, b.length);
  for (let i = 0; i < a.length; i++) assert.ok(Math.abs(a[i] - b[i]) < tol, `${[...Array.from(a)]} is not ${[...Array.from(b)]}`);
};
const apply = (m: Float32Array, p: Vec3): Vec3 =>
  [0, 1, 2].map((r) => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]) as Vec3;

/** A capture camera at `at`, looking at `target`, in COLMAP's x_c = R x_w + t. */
function camera(at: Vec3, target: Vec3): CaptureCamera {
  const R = lookRotation([target[0] - at[0], target[1] - at[1], target[2] - at[2]], [0, 0, 1]);
  const t = [0, 1, 2].map((r) => -(R[3 * r] * at[0] + R[3 * r + 1] * at[1] + R[3 * r + 2] * at[2]));
  return { R, t, fy: 1000, height: 1080, width: 1920 };
}
const target: Vec3 = [1, -2, 0.5];
const ring = Array.from({ length: 12 }, (_, i) => {
  const a = (i / 12) * 2 * Math.PI;
  return camera([target[0] + 4 * Math.cos(a), target[1] + 4 * Math.sin(a), 2], target);
});

test("the view matrix puts the camera at the origin, looking down +z", () => {
  const c = ring[3];
  const m = viewMatrix({ position: cameraCenter(c), R: c.R });
  close(apply(m, cameraCenter(c)), [0, 0, 0]);
  const [x, y, z] = apply(m, target);
  close([x, y], [0, 0]);
  assert.ok(z > 0, "what the camera looks at is in front of it");
});

test("the view matrix is COLMAP's R and t", () => {
  const c = ring[5];
  const m = viewMatrix({ position: cameraCenter(c), R: c.R });
  close([m[12], m[13], m[14]], c.t);
});

test("rotations stay rotations, even looking straight up", () => {
  for (const f of [[1, 2, 3], [0, 0, 1], [0, 0, -1]] as Vec3[]) {
    const R = lookRotation(f, [0, 0, 1]);
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        const d = R[3 * i] * R[3 * j] + R[3 * i + 1] * R[3 * j + 1] + R[3 * i + 2] * R[3 * j + 2];
        close([d], [i === j ? 1 : 0]);
      }
    }
  }
});

test("the whole captured view fits on wide and on tall screens", () => {
  const c = ring[0];
  for (const [w, h] of [[1920, 1080], [3000, 800], [390, 844]]) {
    const f = fitFocal(c, w, h);
    assert.ok(w / (2 * f) >= 960 / 1000 - 1e-9 && h / (2 * f) >= 540 / 1000 - 1e-9);
  }
});

test("cameras in a ring focus on what is in the middle", () => close(focusPoint(ring), target, 1e-6));

test("the tour is a loop with no jump in it", () => {
  const tour = new Tour(ring, 12);
  close(tour.at(0).position, tour.at(tour.length).position);
  close(tour.at(0).position, cameraCenter(ring[0]));
  close(tour.at(-1).position, tour.at(tour.length - 1).position);
  const step = tour.length / 500;
  for (let i = 0; i < 500; i++) {
    const a = tour.at(i * step).position, b = tour.at((i + 1) * step).position;
    assert.ok(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 3 * step);
  }
});

test("blending starts at one pose and ends at the other", () => {
  const pose = (c: CaptureCamera): Pose => ({ position: cameraCenter(c), R: c.R });
  const [a, b] = [pose(ring[0]), pose(ring[2])];
  close(blendPose(a, b, 0).R, a.R);
  close(blendPose(a, b, 1).R, b.R);
  close(blendPose(a, b, 1).position, b.position);
});

test("a slow GPU loses resolution first, then faint splats, and gets both back", () => {
  const q = new AdaptiveResolution(0.5, 1);
  const run = (ms: number, seconds: number) => { for (let t = 0; t < seconds; t += ms / 1000) q.update(ms / 1000); };
  run(40, 2);
  assert.ok(q.scale < 1 && q.cull === 0);
  run(40, 20);
  assert.deepEqual([q.scale, q.cull], [0.5, 0.3]);
  run(16, 60);
  assert.deepEqual([q.scale, q.cull], [1, 0]);
});
