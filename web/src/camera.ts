// Camera model and controls. Cameras use the COLMAP convention the scenes were
// reconstructed in: x right, y down, z forward, world -> camera as x_c = R x_w + t.

export type Vec3 = [number, number, number];

export interface Pose {
  position: Vec3;
  R: number[]; // 9 entries, row-major world -> camera
}

export interface CaptureCamera {
  R: number[];
  t: number[];
  fy: number;
  height: number;
  width?: number;
}

/**
 * Focal length (pixels) for a w x h canvas that keeps the capture camera's whole field of
 * view visible: its vertical FOV on landscape screens, its horizontal FOV on portrait ones.
 */
export function fitFocal(c: CaptureCamera, w: number, h: number): number {
  const tanY = c.height / (2 * c.fy);
  const tanX = tanY * ((c.width ?? c.height * 16 / 9) / c.height);
  return Math.min(h / (2 * tanY), w / (2 * tanX));
}

const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const norm = (a: Vec3): Vec3 => scale(a, 1 / Math.max(1e-12, Math.hypot(...a)));

export function cameraCenter(c: CaptureCamera): Vec3 {
  const R = c.R;
  const t = c.t;
  return [
    -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]),
    -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]),
    -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]),
  ];
}

/** Rows of R are the camera's right, down and forward axes in world space. */
function axesOf(R: number[]) {
  return {
    right: [R[0], R[1], R[2]] as Vec3,
    down: [R[3], R[4], R[5]] as Vec3,
    forward: [R[6], R[7], R[8]] as Vec3,
  };
}

export function lookRotation(forward: Vec3, up: Vec3): number[] {
  const f = norm(forward);
  let down = sub(scale(f, dot(up, f)), up);
  if (Math.hypot(...down) < 1e-6) down = norm(cross(f, [1, 0, 0]));
  down = norm(down);
  const right = norm(cross(down, f));
  return [...right, ...down, ...f];
}

/** Column-major 4x4 world -> camera matrix for the shaders. */
export function viewMatrix(p: Pose): Float32Array<ArrayBuffer> {
  const R = p.R;
  const c = p.position;
  const t = [
    -(R[0] * c[0] + R[1] * c[1] + R[2] * c[2]),
    -(R[3] * c[0] + R[4] * c[1] + R[5] * c[2]),
    -(R[6] * c[0] + R[7] * c[1] + R[8] * c[2]),
  ];
  return new Float32Array([
    R[0], R[3], R[6], 0,
    R[1], R[4], R[7], 0,
    R[2], R[5], R[8], 0,
    t[0], t[1], t[2], 1,
  ]);
}

function slerpRot(a: number[], b: number[], t: number): number[] {
  // interpolate forward and down, then re-orthonormalize (enough for gentle camera paths)
  const fa = axesOf(a).forward, fb = axesOf(b).forward;
  const da = axesOf(a).down, db = axesOf(b).down;
  const f = norm(add(scale(fa, 1 - t), scale(fb, t)));
  const d = norm(add(scale(da, 1 - t), scale(db, t)));
  return lookRotation(f, scale(d, -1));
}

function catmullRom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: number): Vec3 {
  const t2 = t * t, t3 = t2 * t;
  const out: Vec3 = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    out[i] = 0.5 * (2 * p1[i] + (-p0[i] + p2[i]) * t + (2 * p0[i] - 5 * p1[i] + 4 * p2[i] - p3[i]) * t2 +
      (-p0[i] + 3 * p1[i] - 3 * p2[i] + p3[i]) * t3);
  }
  return out;
}

/** Smooth path through a subset of the capture cameras, looped. */
export class Tour {
  private keys: Pose[];
  private lengths: number[] = [];
  private total = 0;

  constructor(cams: CaptureCamera[], count = 24) {
    const step = Math.max(1, Math.floor(cams.length / count));
    this.keys = cams.filter((_, i) => i % step === 0).map((c) => ({ position: cameraCenter(c), R: c.R }));
    for (let i = 0; i < this.keys.length; i++) {
      const a = this.keys[i].position;
      const b = this.keys[(i + 1) % this.keys.length].position;
      const l = Math.hypot(...sub(b, a));
      this.lengths.push(l);
      this.total += l;
    }
  }

  /** Pose at a distance s (scene units) along the loop. */
  at(s: number): Pose {
    const n = this.keys.length;
    let d = ((s % this.total) + this.total) % this.total;
    let i = 0;
    while (d > this.lengths[i] && i < n - 1) d -= this.lengths[i++];
    const t = this.lengths[i] > 0 ? d / this.lengths[i] : 0;
    const k = (j: number) => this.keys[((j % n) + n) % n];
    const e = t * t * (3 - 2 * t);
    return {
      position: catmullRom(k(i - 1).position, k(i).position, k(i + 1).position, k(i + 2).position, t),
      R: slerpRot(k(i).R, k(i + 1).R, e),
    };
  }

  get length() {
    return this.total;
  }
}

/** Orbit / pan / dolly / WASD controller with damping. */
export class Controls {
  target: Vec3;
  distance: number;
  yaw = 0;
  pitch = 0;
  private up: Vec3;
  private e1: Vec3;
  private e2: Vec3;
  private vel = { yaw: 0, pitch: 0, pan: [0, 0] as [number, number], zoom: 0 };
  private keys = new Set<string>();
  private pointers = new Map<number, { x: number; y: number }>();
  private pinch = 0;
  onInteract: () => void = () => {};

  constructor(private el: HTMLElement, up: Vec3, private sceneScale: number) {
    this.up = norm(up);
    const any: Vec3 = Math.abs(this.up[0]) < 0.9 ? [1, 0, 0] : [0, 0, 1];
    this.e1 = norm(cross(this.up, any));
    this.e2 = cross(this.up, this.e1);
    this.target = [0, 0, 0];
    this.distance = sceneScale;
    this.bind();
  }

  private forward(): Vec3 {
    const cp = Math.cos(this.pitch);
    return norm(add(add(scale(this.e1, cp * Math.cos(this.yaw)), scale(this.e2, cp * Math.sin(this.yaw))),
      scale(this.up, Math.sin(this.pitch))));
  }

  /** Take over from an arbitrary pose (e.g. where the tour was). */
  setFromPose(p: Pose, distance: number) {
    const f = axesOf(p.R).forward;
    this.distance = distance;
    this.target = add(p.position, scale(f, distance));
    this.pitch = Math.asin(Math.max(-1, Math.min(1, dot(f, this.up))));
    this.yaw = Math.atan2(dot(f, this.e2), dot(f, this.e1));
  }

  pose(): Pose {
    const f = this.forward();
    return { position: sub(this.target, scale(f, this.distance)), R: lookRotation(f, this.up) };
  }

  update(dt: number) {
    const damp = Math.exp(-dt * 9);
    this.yaw += this.vel.yaw;
    this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch + this.vel.pitch));
    const { right, down } = axesOf(this.pose().R);
    const panScale = this.distance * 0.0016;
    this.target = add(this.target, add(scale(right, -this.vel.pan[0] * panScale), scale(down, -this.vel.pan[1] * panScale)));
    this.distance = Math.max(0.05 * this.sceneScale, Math.min(20 * this.sceneScale, this.distance * Math.exp(this.vel.zoom)));
    this.vel.yaw *= damp;
    this.vel.pitch *= damp;
    this.vel.pan[0] *= damp;
    this.vel.pan[1] *= damp;
    this.vel.zoom *= damp;

    // keyboard flight moves the orbit target along the view
    const f = this.forward();
    const r = norm(cross(f, this.up));
    let move: Vec3 = [0, 0, 0];
    if (this.keys.has("KeyW") || this.keys.has("ArrowUp")) move = add(move, f);
    if (this.keys.has("KeyS") || this.keys.has("ArrowDown")) move = sub(move, f);
    if (this.keys.has("KeyD") || this.keys.has("ArrowRight")) move = add(move, r);
    if (this.keys.has("KeyA") || this.keys.has("ArrowLeft")) move = sub(move, r);
    if (this.keys.has("KeyE")) move = add(move, this.up);
    if (this.keys.has("KeyQ")) move = sub(move, this.up);
    if (move.some((v) => v !== 0)) {
      this.target = add(this.target, scale(norm(move), dt * 0.35 * this.sceneScale));
    }
  }

  private bind() {
    const el = this.el;
    el.addEventListener("pointerdown", (e) => {
      el.setPointerCapture(e.pointerId);
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      this.pinch = 0;
      this.onInteract();
    });
    el.addEventListener("pointermove", (e) => {
      const prev = this.pointers.get(e.pointerId);
      if (!prev) return;
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (this.pointers.size === 2) {
        const [a, b] = [...this.pointers.values()];
        const dist = Math.hypot(a.x - b.x, a.y - b.y);
        if (this.pinch) this.vel.zoom -= Math.log(dist / this.pinch) * 0.5;
        this.pinch = dist;
        this.vel.pan[0] += dx * 0.25;
        this.vel.pan[1] += dy * 0.25;
      } else if (e.buttons & 2 || e.buttons & 4 || e.shiftKey) {
        this.vel.pan[0] += dx * 0.3;
        this.vel.pan[1] += dy * 0.3;
      } else {
        this.vel.yaw -= dx * 0.0009;
        this.vel.pitch += dy * 0.0009;
      }
    });
    const end = (e: PointerEvent) => {
      this.pointers.delete(e.pointerId);
      this.pinch = 0;
    };
    el.addEventListener("pointerup", end);
    el.addEventListener("pointercancel", end);
    el.addEventListener("contextmenu", (e) => e.preventDefault());
    el.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.vel.zoom += Math.sign(e.deltaY) * Math.min(Math.abs(e.deltaY), 120) * 0.0009;
        this.onInteract();
      },
      { passive: false },
    );
    window.addEventListener("keydown", (e) => {
      if ((e.target as HTMLElement)?.closest?.("input, select, textarea, button")) return;
      if (/^(Key[WASDQE]|Arrow)/.test(e.code)) {
        this.keys.add(e.code);
        this.onInteract();
      }
    });
    window.addEventListener("keyup", (e) => this.keys.delete(e.code));
    window.addEventListener("blur", () => this.keys.clear());
  }
}

/** Line segments outlining each capture camera as a small pyramid (apex at its center). */
export function frustumLines(cams: CaptureCamera[], size: number): Float32Array<ArrayBuffer> {
  const out: number[] = [];
  for (const c of cams) {
    const o = cameraCenter(c);
    const { right, down, forward } = axesOf(c.R);
    const ty = c.height / (2 * c.fy);
    const tx = ty * ((c.width ?? c.height * 16 / 9) / c.height);
    const corner = (sx: number, sy: number): Vec3 =>
      add(o, scale(add(add(forward, scale(right, sx * tx)), scale(down, sy * ty)), size));
    const k = [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)];
    for (let i = 0; i < 4; i++) {
      out.push(...o, ...k[i]); // apex to corner
      out.push(...k[i], ...k[(i + 1) % 4]); // image rectangle
    }
  }
  return new Float32Array(out);
}

/** The point the capture cameras look at: least-squares nearest point to all their rays. */
export function focusPoint(cams: CaptureCamera[]): Vec3 {
  const A = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  const b = [0, 0, 0];
  for (const c of cams) {
    const o = cameraCenter(c);
    const f = axesOf(c.R).forward;
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        const m = (i === j ? 1 : 0) - f[i] * f[j];
        A[3 * i + j] += m;
        b[i] += m * o[j];
      }
    }
  }
  // solve the 3x3 system with Cramer's rule
  const det3 = (m: number[]) =>
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
    m[2] * (m[3] * m[7] - m[4] * m[6]);
  const D = det3(A);
  if (Math.abs(D) < 1e-9) return cameraCenter(cams[0]);
  const col = (k: number) => A.map((v, idx) => (idx % 3 === k ? b[Math.floor(idx / 3)] : v));
  return [det3(col(0)) / D, det3(col(1)) / D, det3(col(2)) / D];
}

/** A pose pulled back from `p` along its line to `target`, raised, looking at `target`. */
export function pullBack(p: Pose, target: Vec3, up: Vec3, distance: number, rise: number): Pose {
  const away = norm(sub(p.position, target));
  const position = add(add(target, scale(away, distance)), scale(norm(up), rise));
  return { position, R: lookRotation(sub(target, position), norm(up)) };
}

export function blendPose(a: Pose, b: Pose, t: number): Pose {
  const fa = axesOf(a.R).forward;
  const fb = axesOf(b.R).forward;
  const up = scale(add(scale(axesOf(a.R).down, 1 - t), scale(axesOf(b.R).down, t)), -1);
  return {
    position: add(scale(a.position, 1 - t), scale(b.position, t)),
    R: lookRotation(norm(add(scale(fa, 1 - t), scale(fb, t))), norm(up)),
  };
}
