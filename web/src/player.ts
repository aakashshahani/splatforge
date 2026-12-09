// A self-contained live scene on a canvas: loads a scene, runs a camera, renders only
// while visible. Used by the story page (hero and the search demo).
import {
  blendPose, cameraCenter, fitFocal, focusPoint, frustumLines, pullBack, Tour, viewMatrix,
  type CaptureCamera, type Pose, type Vec3,
} from "./camera";
import { AdaptiveResolution } from "./adaptive";
import { loadScene } from "./loader";
import { getJson } from "./net";
import { SplatRenderer } from "./renderer";
import { SceneSearch } from "./semantic";

export interface Manifest {
  file: string;
  splats: number;
  sh_degree: number;
  near: number;
  far: number;
  depth_range: [number, number];
  cameras: CaptureCamera[];
  scale: number;
  up: Vec3;
  searchable?: boolean;
}

const BACKGROUND: [number, number, number] = [30 / 255, 35 / 255, 38 / 255];

export class ScenePlayer {
  splatScale = 1;
  mode = 0;
  searchTarget = 0;
  /** 0..1 visibility of the capture-camera frustums */
  linesMix = 0;
  /** 0..1 pull back from the capture path to an overview of all the capture cameras */
  overview = 0;
  private focus: Vec3 | null = null;
  private rig = 1;
  private linesReady = false;
  private searchMix = 0;
  private search: SceneSearch | null = null;
  private visible = true;
  private res = new AdaptiveResolution(0.5, 1);
  private tourDist = 0;
  private start = performance.now();
  readonly tour: Tour;
  /** pointer position in [-1, 1]^2, eased into a small camera shift (0 disables) */
  private parallax = { x: 0, y: 0, tx: 0, ty: 0, amount: 0 };

  private constructor(
    private canvas: HTMLCanvasElement,
    private renderer: SplatRenderer,
    readonly manifest: Manifest,
    readonly dir: string,
    /** returns the camera pose for this frame; default flies the capture path */
    public pose: ((tour: Tour, dist: number) => Pose) | null,
    private speed: number,
  ) {
    this.tour = new Tour(manifest.cameras);
    new IntersectionObserver(([e]) => (this.visible = e.isIntersecting)).observe(canvas);
    requestAnimationFrame((t) => this.loop(t, t));
  }

  static async create(
    canvas: HTMLCanvasElement,
    dir: string,
    opts: { speed?: number; still?: boolean; parallax?: number; onProgress?: (f: number) => void } = {},
  ) {
    const renderer = await SplatRenderer.create(canvas);
    const manifest = await getJson<Manifest>(`${dir}/manifest.json`);
    const c0 = manifest.cameras[0];
    const still: Pose = { position: cameraCenter(c0) as Vec3, R: c0.R };
    const player = new ScenePlayer(canvas, renderer, manifest, dir,
      opts.still ? () => still : null, opts.speed ?? 90);
    if (opts.parallax) {
      player.parallax.amount = opts.parallax * manifest.scale;
      window.addEventListener("pointermove", (e) => {
        player.parallax.tx = (e.clientX / window.innerWidth) * 2 - 1;
        player.parallax.ty = (e.clientY / window.innerHeight) * 2 - 1;
      }, { passive: true });
    }
    loadScene(`${dir}/${manifest.file}`, {
      onHeader: (h) => renderer.allocate(h),
      onChunks: (first, headers, words) =>
        renderer.upload(first, headers, words, (performance.now() - player.start) / 1000),
      onProgress: (f) => opts.onProgress?.(f),
    }).catch((e) => console.error(e));
    return player;
  }

  get threshold() {
    return this.search?.threshold ?? 0.55;
  }

  async loadSearch(): Promise<SceneSearch> {
    if (!this.search) {
      this.search = await SceneSearch.load(this.dir);
      this.renderer.setSemantic(this.search.codes, this.search.numCodes);
    }
    return this.search;
  }

  async highlight(embedding: ArrayLike<number> | null) {
    if (!embedding) {
      this.searchTarget = 0;
      return null;
    }
    const s = await this.loadSearch();
    const r = s.score(embedding);
    this.renderer.setScores(r.scores);
    this.searchTarget = 1;
    return r;
  }

  private loop(now: number, last: number) {
    const dt = Math.min(0.1, (now - last) / 1000);
    if (this.visible) {
      const c = this.canvas;
      this.res.update(dt);
      const [w, h] = this.res.size(c.clientWidth, c.clientHeight);
      if (c.width !== w || c.height !== h) {
        c.width = w;
        c.height = h;
      }
      this.tourDist += dt * (this.tour.length / this.speed);
      let base = this.pose ? this.pose(this.tour, this.tourDist) : this.tour.at(this.tourDist);
      if (this.overview > 0) {
        if (!this.focus) {
          this.focus = focusPoint(this.manifest.cameras);
          const f = this.focus;
          this.rig = Math.max(...this.manifest.cameras.map((c) => {
            const o = cameraCenter(c);
            return Math.hypot(o[0] - f[0], o[1] - f[1], o[2] - f[2]);
          }));
        }
        const e = this.overview * this.overview * (3 - 2 * this.overview);
        const far = pullBack(base, this.focus, this.manifest.up, this.rig * 2.1, this.rig * 1.1);
        base = blendPose(base, far, e);
      }
      const px = this.parallax;
      const ease = Math.min(1, dt * 3);
      px.x += (px.tx - px.x) * ease;
      px.y += (px.ty - px.y) * ease;
      const R = base.R;
      const dx = px.x * px.amount;
      const dy = px.y * px.amount * 0.6;
      const pose = {
        R,
        position: [
          base.position[0] + R[0] * dx + R[3] * dy,
          base.position[1] + R[1] * dx + R[4] * dy,
          base.position[2] + R[2] * dx + R[5] * dy,
        ] as [number, number, number],
      };
      const fy = fitFocal(this.manifest.cameras[0], w, h);
      if (this.linesMix > 0 && !this.linesReady) {
        // every other camera, small: enough to read as a ring without turning into a mesh
        const cams = this.manifest.cameras.filter((_, i) => i % 2 === 0);
        this.renderer.setLines(frustumLines(cams, 0.045 * this.manifest.scale));
        this.linesReady = true;
      }
      const m = this.manifest;
      this.searchMix += (this.searchTarget - this.searchMix) * Math.min(1, dt * 5);
      this.renderer.frame(
        {
          view: viewMatrix(pose),
          campos: pose.position,
          focal: [fy, fy],
          principal: [w / 2, h / 2],
          viewport: [w, h],
          shDegree: m.sh_degree,
          mode: this.mode,
          time: (now - this.start) / 1000,
          near: m.near,
          far: m.far,
          splatScale: this.splatScale,
          depthRange: m.depth_range,
          searchMix: this.searchMix,
          searchThreshold: this.threshold,
          linesMix: this.linesMix,
          cullOpacity: this.res.cull,
        },
        BACKGROUND,
      );
    }
    requestAnimationFrame((t) => this.loop(t, now));
  }
}
