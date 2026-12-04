// A self-contained live scene on a canvas: loads a scene, runs a camera, renders only
// while visible. Used by the story page (hero and the search demo).
import { cameraCenter, Tour, viewMatrix, type CaptureCamera, type Pose, type Vec3 } from "./camera";
import { loadScene } from "./loader";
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
  searchable?: boolean;
}

const BACKGROUND: [number, number, number] = [30 / 255, 35 / 255, 38 / 255];

export class ScenePlayer {
  splatScale = 1;
  mode = 0;
  searchTarget = 0;
  private searchMix = 0;
  private search: SceneSearch | null = null;
  private visible = true;
  private tourDist = 0;
  private start = performance.now();
  readonly tour: Tour;
  private fovY: number;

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
    const c0 = manifest.cameras[0];
    this.fovY = 2 * Math.atan(c0.height / (2 * c0.fy));
    new IntersectionObserver(([e]) => (this.visible = e.isIntersecting)).observe(canvas);
    requestAnimationFrame((t) => this.loop(t, t));
  }

  static async create(canvas: HTMLCanvasElement, dir: string, opts: { speed?: number; still?: boolean } = {}) {
    const renderer = await SplatRenderer.create(canvas);
    const manifest: Manifest = await (await fetch(`${dir}/manifest.json`)).json();
    const c0 = manifest.cameras[0];
    const still: Pose = { position: cameraCenter(c0) as Vec3, R: c0.R };
    const player = new ScenePlayer(canvas, renderer, manifest, dir,
      opts.still ? () => still : null, opts.speed ?? 90);
    loadScene(`${dir}/${manifest.file}`, {
      onHeader: (h) => renderer.allocate(h),
      onChunks: (first, headers, words) =>
        renderer.upload(first, headers, words, (performance.now() - player.start) / 1000),
      onProgress: () => {},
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
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      const w = Math.round(c.clientWidth * dpr);
      const h = Math.round(c.clientHeight * dpr);
      if (c.width !== w || c.height !== h) {
        c.width = w;
        c.height = h;
      }
      this.tourDist += dt * (this.tour.length / this.speed);
      const pose = this.pose ? this.pose(this.tour, this.tourDist) : this.tour.at(this.tourDist);
      const fy = h / (2 * Math.tan(this.fovY / 2));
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
        },
        BACKGROUND,
      );
    }
    requestAnimationFrame((t) => this.loop(t, now));
  }
}
