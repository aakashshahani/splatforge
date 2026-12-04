import "./style.css";
import { cameraCenter, Controls, Tour, viewMatrix, type CaptureCamera, type Pose, type Vec3 } from "./camera";
import { loadScene } from "./loader";
import { SplatRenderer } from "./renderer";

interface SceneEntry {
  id: string;
  title: string;
}

interface Manifest {
  title: string;
  file: string;
  splats: number;
  sh_degree: number;
  up: Vec3;
  near: number;
  far: number;
  scale: number;
  depth_range: [number, number];
  cameras: CaptureCamera[];
  facts: [string, string, string?][];
  credit: string;
}

const $ = <T extends Element>(sel: string) => document.querySelector(sel) as T;
const canvas = $<HTMLCanvasElement>("#view");
const progress = $<HTMLElement>(".progress");
const progressBar = $<HTMLElement>(".progress span");
const hint = $<HTMLElement>(".hint");
const tourButton = $<HTMLButtonElement>(".tour");
const aboutToggle = $<HTMLButtonElement>(".about-toggle");
const about = $<HTMLElement>("#about");
const statSplats = $<HTMLElement>("#stat-splats");
const statVisible = $<HTMLElement>("#stat-visible");
const statFps = $<HTMLElement>("#stat-fps");

const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const BACKGROUND: [number, number, number] = [30 / 255, 35 / 255, 38 / 255];
const base = import.meta.env.BASE_URL;

const formatCount = (n: number) =>
  n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : n >= 1e3 ? `${Math.round(n / 1e3)}k` : `${n}`;

function showFallback(reason: string) {
  $<HTMLElement>(".fallback").hidden = false;
  for (const el of document.querySelectorAll<HTMLElement>(".top .scenes, .bottom, .hint, .progress")) {
    el.hidden = true;
  }
  const detail: Record<string, string> = {
    "no-webgpu": "Your browser does not expose WebGPU.",
    "no-adapter": "WebGPU is available, but no compatible GPU adapter was found.",
    "too-big": "This scene is larger than your GPU allows in a single buffer.",
  };
  $<HTMLElement>(".fallback-detail").textContent = detail[reason] ?? "";
}

async function main() {
  let renderer: SplatRenderer;
  try {
    renderer = await SplatRenderer.create(canvas);
  } catch (e) {
    showFallback((e as Error).message);
    return;
  }
  for (const el of document.querySelectorAll(".scenes, .modes, .actions button, .about")) {
    el.classList.add("glass");
  }

  if (new URLSearchParams(location.search).has("selftest")) {
    const { runSelfTest } = await import("./selftest");
    await runSelfTest(renderer);
    return;
  }

  const scenes: SceneEntry[] = await (await fetch(`${base}scenes/index.json`)).json();
  const nav = $<HTMLElement>(".scenes");
  for (const s of scenes) {
    const b = document.createElement("button");
    b.textContent = s.title;
    b.dataset.id = s.id;
    b.addEventListener("click", () => open(s.id));
    nav.append(b);
  }

  if (matchMedia("(pointer: coarse)").matches) {
    hint.textContent = "Drag to look around, pinch to zoom, two fingers to pan";
  }

  let mode = 0;
  for (const b of document.querySelectorAll<HTMLButtonElement>(".modes button")) {
    b.addEventListener("click", () => setMode(Number(b.dataset.mode)));
  }
  const setMode = (m: number) => {
    mode = m;
    for (const b of document.querySelectorAll<HTMLButtonElement>(".modes button")) {
      b.setAttribute("aria-checked", String(Number(b.dataset.mode) === m));
    }
  };
  window.addEventListener("keydown", (e) => {
    if (e.key >= "1" && e.key <= "4" && !(e.target as HTMLElement).closest("input")) setMode(Number(e.key) - 1);
  });

  const setAbout = (openIt: boolean) => {
    about.hidden = !openIt;
    aboutToggle.setAttribute("aria-expanded", String(openIt));
  };
  aboutToggle.addEventListener("click", () => setAbout(about.hidden));
  about.querySelector(".close")!.addEventListener("click", () => setAbout(false));
  window.addEventListener("keydown", (e) => e.key === "Escape" && setAbout(false));

  // ---- per-scene state ----
  let manifest: Manifest | null = null;
  let controls: Controls | null = null;
  let tour: Tour | null = null;
  let touring = !reducedMotion;
  let tourDist = 0;
  let abort: AbortController | null = null;
  let start = performance.now();
  let fovY = 0.9;

  const stopTour = () => {
    if (!touring || !tour || !controls) return;
    touring = false;
    controls.setFromPose(tour.at(tourDist), manifest!.scale * 0.6);
    tourButton.hidden = false;
    hint.classList.add("gone");
  };
  tourButton.addEventListener("click", () => {
    touring = true;
    tourButton.hidden = true;
  });

  async function open(id: string) {
    abort?.abort();
    abort = new AbortController();
    for (const b of nav.querySelectorAll<HTMLButtonElement>("button")) {
      b.setAttribute("aria-current", String(b.dataset.id === id));
    }
    history.replaceState(null, "", `#${id}`);

    const m: Manifest = await (await fetch(`${base}scenes/${id}/manifest.json`)).json();
    manifest = m;
    renderSceneInfo(m);
    const cam0 = m.cameras[0];
    fovY = 2 * Math.atan(cam0.height / (2 * cam0.fy));
    tour = new Tour(m.cameras);
    tourDist = 0;
    if (!controls) {
      controls = new Controls(canvas, m.up, m.scale);
      controls.onInteract = stopTour;
    }
    const startPose: Pose = { position: cameraCenter(cam0), R: cam0.R };
    controls.setFromPose(startPose, m.scale * 0.6);
    touring = !reducedMotion;
    tourButton.hidden = touring;
    if (reducedMotion) tourButton.textContent = "Play tour";

    progress.classList.remove("done");
    progressBar.style.transform = "scaleX(0)";
    statSplats.textContent = "0";
    start = performance.now();
    try {
      await loadScene(
        `${base}scenes/${id}/${m.file}`,
        {
          onHeader: (h) => {
            renderer.destroy();
            renderer.allocate(h);
          },
          onChunks: (first, headers, words) => {
            renderer.upload(first, headers, words, (performance.now() - start) / 1000);
            statSplats.textContent = formatCount(Math.min(renderer.loaded, m.splats));
          },
          onProgress: (f) => {
            progressBar.style.transform = `scaleX(${f})`;
            if (f >= 1) progress.classList.add("done");
          },
        },
        abort.signal,
      );
    } catch (e) {
      if ((e as Error).name === "AbortError") return;
      if ((e as Error).message === "too-big") showFallback("too-big");
      else console.error(e);
    }
  }

  function renderSceneInfo(m: Manifest) {
    $<HTMLElement>("#about-title").textContent = m.title;
    const words = m.splats >= 1e6 ? `${(m.splats / 1e6).toFixed(1)} million` : `${Math.round(m.splats / 1e3)} thousand`;
    $<HTMLElement>("[data-k='splats-words']").textContent = words;
    const facts = $<HTMLElement>(".facts");
    facts.replaceChildren();
    for (const [k, v, note] of m.facts) {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      if (note) {
        const s = document.createElement("small");
        s.textContent = ` ${note}`;
        dd.append(s);
      }
      facts.append(dt, dd);
    }
    $<HTMLElement>("#credit").textContent = m.credit;
    document.title = `splatforge: ${m.title}`;
  }

  // ---- frame loop ----
  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const w = Math.round(canvas.clientWidth * dpr);
    const h = Math.round(canvas.clientHeight * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
  };

  // ?record: no animation loop; an external driver renders exact tour positions
  const recording = new URLSearchParams(location.search).has("record");
  (window as unknown as Record<string, unknown>).__splatforge = {
    ready: () => !!manifest && renderer.loaded >= (manifest?.splats ?? Infinity),
    renderTour: async (fraction: number, w: number, h: number) => {
      if (!manifest || !tour) return;
      canvas.width = w;
      canvas.height = h;
      const pose = tour.at(fraction * tour.length);
      const fy = h / (2 * Math.tan(fovY / 2));
      renderer.frame(
        {
          view: viewMatrix(pose), campos: pose.position, focal: [fy, fy], principal: [w / 2, h / 2],
          viewport: [w, h], shDegree: manifest.sh_degree, mode, time: 1e6, near: manifest.near,
          far: manifest.far, splatScale: 1, depthRange: manifest.depth_range,
        },
        BACKGROUND,
      );
      await renderer.idle();
    },
  };
  if (recording) {
    document.body.classList.add("recording");
  }

  let last = performance.now();
  let fpsAccum = 0;
  let fpsFrames = 0;
  let statTimer = 0;
  const loop = (now: number) => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    resize();
    if (manifest && controls && tour) {
      let pose: Pose;
      if (touring) {
        tourDist += dt * (tour.length / 70);
        pose = tour.at(tourDist);
      } else {
        controls.update(dt);
        pose = controls.pose();
      }
      const fy = canvas.height / (2 * Math.tan(fovY / 2));
      renderer.frame(
        {
          view: viewMatrix(pose),
          campos: pose.position,
          focal: [fy, fy],
          principal: [canvas.width / 2, canvas.height / 2],
          viewport: [canvas.width, canvas.height],
          shDegree: manifest.sh_degree,
          mode,
          time: (now - start) / 1000,
          near: manifest.near,
          far: manifest.far,
          splatScale: 1,
          depthRange: manifest.depth_range,
        },
        BACKGROUND,
      );
    }
    fpsAccum += dt;
    fpsFrames++;
    statTimer += dt;
    if (statTimer > 0.5) {
      statFps.textContent = String(Math.round(fpsFrames / fpsAccum));
      fpsAccum = 0;
      fpsFrames = 0;
      statTimer = 0;
      if (renderer.loaded) renderer.visibleCount().then((n) => (statVisible.textContent = formatCount(n)));
    }
    if (!recording) requestAnimationFrame(loop);
  };
  if (!recording) requestAnimationFrame(loop);

  const initial = location.hash.slice(1);
  open(scenes.some((s) => s.id === initial) ? initial : scenes[0].id);
}

main();
