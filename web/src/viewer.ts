// The full-screen viewer (viewer.html). Loads one scene at a time, flies the capture
// path until you touch anything, and layers the view modes, text search and camera
// frustums on top of the same renderer the story page uses.
//
// URL: viewer.html#truck opens a scene, ?q=wheel also runs a search once it's ready,
// ?selftest runs the GPU sort tests, ?record hands control to scripts/record.mjs.
import "./style.css";
import { cameraCenter, Controls, fitFocal, frustumLines, Tour, viewMatrix, type CaptureCamera, type Pose, type Vec3 } from "./camera";
import { AdaptiveResolution } from "./adaptive";
import { loadScene } from "./loader";
import { getJson } from "./net";
import { SplatRenderer } from "./renderer";
import { SceneSearch, textEncoder } from "./semantic";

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
  searchable?: boolean;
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
    "load-failed": "This scene did not finish loading. Reload the page to try again.",
    "device-lost": "The browser reset the GPU. Reload the page to try again.",
  };
  if (reason === "load-failed") {
    $<HTMLElement>(".fallback h1").textContent = "The scene did not load";
    $<HTMLElement>(".fallback p").hidden = true; // the one about browsers: this one is fine
  }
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
  renderer.device.lost.then((info) => {
    if (info.reason !== "destroyed") showFallback("device-lost");
  });
  // only switch the panels to frosted glass once we know there's a scene behind them
  for (const el of document.querySelectorAll(".scenes, .modes, .actions button, .about")) {
    el.classList.add("glass");
  }

  if (new URLSearchParams(location.search).has("selftest")) {
    const { runSelfTest } = await import("./selftest");
    await runSelfTest(renderer);
    return;
  }

  let scenes: SceneEntry[];
  try {
    scenes = await getJson<SceneEntry[]>(`${base}scenes/index.json`);
  } catch (e) {
    console.error(e);
    showFallback("load-failed");
    return;
  }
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
  let currentId = "";

  // The tour flies the original capture path, so the first thing people see is a view the
  // model was trained near (it looks its best there). Any input hands control over,
  // starting from wherever the tour happened to be rather than jumping back.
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
    currentId = id;
    if (camsTarget) {
      camsTarget = 0;
      camsMix = 0;
      $<HTMLButtonElement>(".cams").setAttribute("aria-pressed", "false");
    }
    // switching scenes mid-download: drop the old stream instead of letting it keep
    // writing chunks into buffers that now belong to the new scene
    abort?.abort();
    const ctl = new AbortController();
    abort = ctl;
    for (const b of nav.querySelectorAll<HTMLButtonElement>("button")) {
      b.setAttribute("aria-current", String(b.dataset.id === id));
    }
    history.replaceState(null, "", `#${id}`);

    let m: Manifest;
    try {
      m = await getJson<Manifest>(`${base}scenes/${id}/manifest.json`, { signal: ctl.signal });
    } catch (e) {
      if (currentId === id && (e as Error).name !== "AbortError") {
        console.error(e);
        showFallback("load-failed");
      }
      return;
    }
    // another scene was picked while this manifest was loading
    if (currentId !== id) return;
    manifest = m;
    renderSceneInfo(m);
    const cam0 = m.cameras[0];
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
            // buffer sizes come from the header, so this is the earliest point we can
            // allocate; search setup waits for it too because it binds into those buffers
            renderer.destroy();
            renderer.allocate(h);
            showSearch(m, id);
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
        ctl.signal,
      );
    } catch (e) {
      if ((e as Error).name === "AbortError" || currentId !== id) return;
      if ((e as Error).message === "too-big") showFallback("too-big");
      else {
        console.error(e);
        showFallback("load-failed");
      }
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

  // ---- text search ----
  const searchBox = $<HTMLElement>(".search");
  const searchForm = $<HTMLFormElement>(".search-form");
  const searchInput = $<HTMLInputElement>("#search-input");
  const searchClear = $<HTMLButtonElement>(".search-clear");
  const chipsEl = $<HTMLElement>(".chips");
  const searchStatus = $<HTMLElement>(".search-status");
  let search: SceneSearch | null = null;
  let searchLoading: Promise<SceneSearch> | null = null;
  let searchTarget = 0; // 0 or 1, eased toward every frame
  let searchMix = 0;
  let searchThreshold = 0.55;
  // bumped on every new query or clear, so a slow model download for an old query
  // can't paint its result over a newer one
  let searchToken = 0;

  const setChipPressed = (label: string | null) => {
    for (const b of chipsEl.querySelectorAll("button")) {
      b.setAttribute("aria-pressed", String(b.textContent === label));
    }
  };
  const clearSearch = () => {
    searchToken++;
    searchTarget = 0;
    searchInput.value = "";
    searchClear.hidden = true;
    searchStatus.textContent = "";
    setChipPressed(null);
  };
  const ensureSearch = (id: string) => {
    if (!searchLoading) {
      const p = SceneSearch.load(`${base}scenes/${id}`).then((s) => {
        // only bind into the renderer if this is still the scene on screen
        if (id === currentId) {
          search = s;
          renderer.setSemantic(s.codes, s.numCodes);
          searchThreshold = s.threshold;
        }
        return s;
      });
      // a failed load is not kept, so the next search tries again
      p.catch(() => {
        if (searchLoading === p) searchLoading = null;
      });
      searchLoading = p;
    }
    return searchLoading;
  };
  const runQuery = async (label: string, embedding: () => Promise<ArrayLike<number>>) => {
    const token = ++searchToken;
    searchClear.hidden = false;
    setChipPressed(label);
    try {
      const s = await ensureSearch(currentId);
      const q = await embedding();
      if (token !== searchToken) return;
      const r = s.score(q);
      renderer.setScores(r.scores);
      searchTarget = 1;
      searchStatus.textContent =
        r.best < s.threshold
          ? `Nothing in this scene clearly matches “${label}”.`
          : `Highlighting “${label}”`;
    } catch (e) {
      if (token !== searchToken) return;
      console.error(e);
      searchStatus.textContent = "Search could not load. Check your connection and try again.";
    }
  };
  searchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = searchInput.value.trim();
    if (!text) return clearSearch();
    // typed text that matches a suggestion skips the 60 MB text model entirely
    const chip = search?.suggestions.find((c) => c.label.toLowerCase() === text.toLowerCase());
    if (chip) return void runQuery(chip.label, async () => chip.embedding);
    runQuery(text, async () => {
      const embed = await textEncoder((f) => {
        searchStatus.textContent = `Loading the language model, ${Math.round(f * 100)}%`;
      });
      searchStatus.textContent = "Searching…";
      return embed(text);
    });
  });
  searchInput.addEventListener("input", () => (searchClear.hidden = !searchInput.value));
  searchInput.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      clearSearch();
      searchInput.blur();
    }
  });
  searchClear.addEventListener("click", clearSearch);

  const showSearch = async (m: Manifest, id: string) => {
    clearSearch();
    search = null;
    searchLoading = null;
    searchMix = 0;
    chipsEl.replaceChildren();
    searchBox.hidden = !m.searchable;
    if (!m.searchable) return;
    const s = await ensureSearch(id);
    if (id !== currentId) return;
    for (const c of s.suggestions) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = c.label;
      b.setAttribute("aria-pressed", "false");
      b.addEventListener("click", () => {
        searchInput.value = c.label;
        runQuery(c.label, async () => c.embedding);
      });
      chipsEl.append(b);
    }
    // ?q=word: arrive with a search already showing (the story page links here this way)
    const q = new URLSearchParams(location.search).get("q");
    const chip = q && s.suggestions.find((c) => c.label.toLowerCase() === q.toLowerCase());
    if (chip) {
      searchInput.value = chip.label;
      runQuery(chip.label, async () => chip.embedding);
    }
  };

  // ---- capture cameras ----
  const camsButton = $<HTMLButtonElement>(".cams");
  let camsTarget = 0;
  let camsMix = 0;
  let camsFor = "";
  const toggleCams = () => {
    camsTarget = camsTarget ? 0 : 1;
    camsButton.setAttribute("aria-pressed", String(!!camsTarget));
    if (camsTarget && manifest && camsFor !== currentId) {
      renderer.setLines(frustumLines(manifest.cameras, 0.07 * manifest.scale));
      camsFor = currentId;
    }
  };
  camsButton.addEventListener("click", toggleCams);
  window.addEventListener("keydown", (e) => {
    if (e.code === "KeyC" && !(e.target as HTMLElement).closest("input")) toggleCams();
  });

  // ---- frame loop ----
  const res = new AdaptiveResolution(0.5, 1);
  const resize = (dt: number) => {
    res.update(dt);
    const [w, h] = res.size(canvas.clientWidth, canvas.clientHeight);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
  };

  // ?record: no animation loop; an external driver renders exact tour positions
  const recording = new URLSearchParams(location.search).has("record");
  (window as unknown as Record<string, unknown>).__splatforge = {
    ready: () => !!manifest && renderer.loaded >= (manifest?.splats ?? Infinity),
    /** highlight a suggestion by label (or clear with null) for recorded frames */
    search: async (label: string | null) => {
      if (!label) return void (searchTarget = 0);
      const s = await ensureSearch(currentId);
      const chip = s.suggestions.find((c) => c.label === label);
      if (!chip) throw new Error(`no suggestion "${label}"`);
      renderer.setScores(s.score(chip.embedding).scores);
      searchTarget = 1;
    },
    suggestions: () => search?.suggestions.map((c) => c.label) ?? [],
    renderTour: async (fraction: number, w: number, h: number) => {
      if (!manifest || !tour) return;
      canvas.width = w;
      canvas.height = h;
      const pose = tour.at(fraction * tour.length);
      const fy = fitFocal(manifest.cameras[0], w, h);
      renderer.frame(
        {
          view: viewMatrix(pose), campos: pose.position, focal: [fy, fy], principal: [w / 2, h / 2],
          viewport: [w, h], shDegree: manifest.sh_degree, mode, time: 1e6, near: manifest.near,
          far: manifest.far, splatScale: 1, depthRange: manifest.depth_range,
          searchMix: searchTarget, searchThreshold,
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
    resize(dt);
    if (manifest && controls && tour) {
      let pose: Pose;
      if (touring) {
        // one lap of the capture path takes about 70 seconds whatever the scene's size
        tourDist += dt * (tour.length / 70);
        pose = tour.at(tourDist);
      } else {
        controls.update(dt);
        pose = controls.pose();
      }
      const fy = fitFocal(manifest.cameras[0], canvas.width, canvas.height);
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
          searchMix,
          searchThreshold,
          linesMix: camsMix,
          cullOpacity: res.cull,
        },
        BACKGROUND,
      );
    }
    camsMix += (camsTarget - camsMix) * Math.min(1, dt * 6);
    searchMix += (searchTarget - searchMix) * Math.min(1, dt * 6);
    if (Math.abs(searchTarget - searchMix) < 0.002) searchMix = searchTarget;
    fpsAccum += dt;
    fpsFrames++;
    statTimer += dt;
    if (statTimer > 0.5) {
      statFps.textContent = String(Math.round(fpsFrames / fpsAccum));
      fpsAccum = 0;
      fpsFrames = 0;
      statTimer = 0;
      // the visible count lives on the GPU; reading it back twice a second is plenty and
      // keeps the readback off the per-frame path
      if (renderer.loaded) renderer.visibleCount().then((n) => (statVisible.textContent = formatCount(n)));
    }
    if (!recording) requestAnimationFrame(loop);
  };
  if (!recording) requestAnimationFrame(loop);

  const initial = location.hash.slice(1);
  open(scenes.some((s) => s.id === initial) ? initial : scenes[0].id);
}

main();
