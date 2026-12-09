import "./story.css";
import { getJson } from "./net";
import { ScenePlayer } from "./player";

// Everything numeric on this page comes from story/data.json, written by
// scripts/export_site.py from real training runs.
interface StoryData {
  gpu: string;
  hero: { scene: string; photos: number; splats: number };
  compression: number;
  timelapse: { frames: { step: number; src: string }[]; caption: string };
  compare: { name: string; photo: string; render: string; psnr: number }[];
  scenes?: { id: string; title: string; dataset: string; thumb: string; splats: number; psnr: number }[];
  profile: { label: string; ms: number; detail: string }[];
  profile_note: string;
  results: {
    scene: string;
    dataset: string;
    psnr: number;
    ssim: number;
    lpips: number; // [-1, 1] inputs, as the lpips package documents
    lpips_paper?: number | null; // [0, 1] inputs, as the 3DGS authors' metrics.py does
    paper_psnr: number;
    paper_ssim: number;
    paper_lpips?: number;
    minutes: number;
    splats: number; // as trained
    mb: number;
  }[];
  results_note: string;
}


const $ = <T extends Element>(sel: string) => document.querySelector(sel) as T;
const base = import.meta.env.BASE_URL;
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const words = (n: number) =>
  n >= 1e6 ? `${(n / 1e6).toFixed(1)} million` : `${Math.round(n / 1e3).toLocaleString()} thousand`;

function fill(key: string, text: string) {
  for (const el of document.querySelectorAll(`[data-k='${key}']`)) el.textContent = text;
}

// ---------------------------------------------------------------- hero

async function hero(data: StoryData) {
  const canvas = $<HTMLCanvasElement>("#hero-canvas");
  const section = $<HTMLElement>(".hero");
  const beats = [...document.querySelectorAll<HTMLElement>(".beat")];
  const cue = $<HTMLElement>(".scroll-cue");
  const masthead = $<HTMLElement>(".masthead");

  let player: ScenePlayer | null = null;
  const smooth = (a: number, b: number, x: number) => {
    const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  };
  // beats and the dissolve follow scroll; the copy works even without WebGPU
  const onScroll = () => {
    const r = section.getBoundingClientRect();
    const travel = section.offsetHeight - window.innerHeight;
    const progress = Math.min(1, Math.max(0, -r.top / Math.max(1, travel)));
    const active = progress < 0.26 ? 0 : progress < 0.6 ? 1 : 2;
    beats.forEach((b, i) => b.classList.toggle("on", i === active));
    cue.style.opacity = progress > 0.05 ? "0" : "1";
    masthead.classList.toggle("solid", r.bottom < 80);
    // whole, then shrinking to reveal the blobs, then whole again
    const shrink = smooth(0.18, 0.5, progress) * (1 - smooth(0.72, 0.95, progress));
    if (player) {
      player.splatScale = 1 - 0.86 * shrink;
      // the third beat is about the photos: pull back and show where each one was taken
      const beat = smooth(0.6, 0.72, progress) * (1 - smooth(0.92, 0.99, progress));
      player.overview = beat;
      player.linesMix = smooth(0.66, 0.76, progress) * (1 - smooth(0.9, 0.97, progress));
    }
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  try {
    const bar = $<HTMLElement>(".hero-progress span");
    player = await ScenePlayer.create(canvas, `${base}scenes/${data.hero.scene}`, {
      still: reducedMotion,
      parallax: reducedMotion ? 0 : 0.035,
      onProgress: (f) => {
        bar.style.transform = `scaleX(${f})`;
        if (f >= 1) bar.parentElement!.classList.add("done");
      },
    });
    onScroll();
  } catch {
    // no WebGPU: show the recorded flight instead of an empty stage
    const img = $<HTMLImageElement>(".hero-fallback");
    img.src = `${base}story/flythrough.webp`;
    img.hidden = false;
    $<HTMLElement>(".hero-progress").hidden = true;
    $<HTMLElement>('.beat[data-beat="0"] .beat-body').textContent =
      "It is a live 3D scene. Your browser can't run it, so this is a recording of one.";
    const note = $<HTMLElement>(".fallback");
    note.hidden = false;
    note.querySelector(".fallback-close")!.addEventListener("click", () => (note.hidden = true));
  }
}

// ----------------------------------------------------------------- ask

async function ask(data: StoryData) {
  const dir = `${base}scenes/${data.hero.scene}`;
  const manifest = await getJson<{ [k: string]: unknown }>(`${dir}/manifest.json`);
  if (!manifest.searchable) return;
  if (!navigator.gpu) {
    // no WebGPU: the section still makes its point with the recorded searches
    $<HTMLElement>("#ask").hidden = false;
    $<HTMLElement>(".ask-link").hidden = false;
    const img = $<HTMLImageElement>(".ask-fallback");
    img.src = `${base}story/search.webp`;
    img.hidden = false;
    $<HTMLElement>(".ask-overlay").hidden = true;
    return;
  }
  const section = $<HTMLElement>("#ask");
  section.hidden = false;
  $<HTMLElement>(".ask-link").hidden = false;
  const caption = $<HTMLElement>("#ask-caption");
  caption.textContent = "Loading the searchable scene…";

  // don't download or render a second scene until someone scrolls near it
  await new Promise<void>((resolve) => {
    const io = new IntersectionObserver(([e]) => {
      if (e.isIntersecting) {
        io.disconnect();
        resolve();
      }
    }, { rootMargin: "900px 0px" });
    io.observe(section);
  });
  const player = await ScenePlayer.create($<HTMLCanvasElement>("#ask-canvas"), dir, { speed: 140 });
  const search = await player.loadSearch();
  // biggest, clearest matches first, so the demo opens on something obvious
  const order = search.suggestions
    .map((s) => ({ s, coverage: search.score(s.embedding).coverage }))
    .sort((a, b) => b.coverage - a.coverage)
    .map((x) => x.s);
  const chips = $<HTMLElement>(".ask-chips");
  const buttons: HTMLButtonElement[] = [];
  let autoplay = !reducedMotion;

  const pick = async (i: number | null) => {
    buttons.forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));
    if (i === null) {
      await player.highlight(null);
      caption.textContent = "Pick a word to search the scene.";
      return;
    }
    const s = order[i];
    $<HTMLAnchorElement>(".ask-open").href =
      `viewer.html?q=${encodeURIComponent(s.label)}#${data.hero.scene}`;
    const r = await player.highlight(s.embedding);
    if (r) {
      caption.textContent = `“${s.label}”: ${(r.coverage * 100).toFixed(1)}% of the scene's blobs match.`;
    }
  };

  order.forEach((s, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = s.label;
    b.setAttribute("aria-pressed", "false");
    b.addEventListener("click", () => {
      autoplay = false;
      pick(b.getAttribute("aria-pressed") === "true" ? null : i);
    });
    chips.append(b);
    buttons.push(b);
  });
  pick(null);

  // cycle through the suggestions until someone clicks one
  let next = 0;
  let inView = false;
  if (autoplay) {
    pick(0);
    next = 1;
  }
  new IntersectionObserver(([e]) => (inView = e.isIntersecting), { threshold: 0.5 }).observe(section);
  window.setInterval(() => {
    if (!autoplay || !inView || !order.length) return;
    pick(next);
    next = (next + 1) % order.length;
  }, 3200);
}

// ----------------------------------------------------------- timelapse

function timelapse(data: StoryData) {
  const frames = data.timelapse.frames;
  const img = $<HTMLImageElement>("#tl-image");
  const slider = $<HTMLInputElement>("#tl-slider");
  const out = $<HTMLOutputElement>("#tl-step");
  const play = $<HTMLButtonElement>(".tl-play");
  $<HTMLElement>("#tl-caption").textContent = data.timelapse.caption;
  slider.max = String(frames.length - 1);

  // warm the cache so scrubbing is instant
  const cache = frames.map((f) => {
    const im = new Image();
    im.decoding = "async";
    im.src = `${base}${f.src}`;
    return im;
  });

  const show = (i: number) => {
    img.src = cache[i].src;
    slider.value = String(i);
    out.textContent = `Step ${frames[i].step.toLocaleString()}`;
  };
  slider.addEventListener("input", () => {
    stop();
    show(Number(slider.value));
  });

  let timer = 0;
  const stop = () => {
    clearInterval(timer);
    timer = 0;
    play.textContent = "Play";
    play.setAttribute("aria-label", "Play");
  };
  play.addEventListener("click", () => {
    if (timer) return stop();
    let i = Number(slider.value);
    if (i >= frames.length - 1) i = 0;
    play.textContent = "Pause";
    play.setAttribute("aria-label", "Pause");
    timer = window.setInterval(() => {
      show(i);
      if (++i >= frames.length) stop();
    }, 70);
  });
  show(0);

  // start playing once, the first time it scrolls into view
  if (!reducedMotion) {
    const io = new IntersectionObserver(([e]) => {
      if (e.isIntersecting) {
        io.disconnect();
        play.click();
      }
    }, { threshold: 0.6 });
    io.observe(img);
  }
}

// ------------------------------------------------------------- compare

function compare(data: StoryData) {
  const frame = $<HTMLElement>("#compare-frame");
  const clip = $<HTMLElement>("#cmp-clip");
  const handle = $<HTMLElement>("#cmp-handle");
  const photo = $<HTMLImageElement>("#cmp-photo");
  const render = $<HTMLImageElement>("#cmp-render");
  const picker = $<HTMLElement>("#cmp-picker");
  const caption = $<HTMLElement>("#cmp-caption");

  const setSplit = (pct: number) => {
    pct = Math.min(100, Math.max(0, pct));
    clip.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    handle.style.left = `${pct}%`;
    handle.setAttribute("aria-valuenow", String(Math.round(pct)));
  };
  let split = 50;
  setSplit(split);

  const fromEvent = (e: PointerEvent) => {
    const r = frame.getBoundingClientRect();
    split = ((e.clientX - r.left) / r.width) * 100;
    setSplit(split);
  };
  frame.addEventListener("pointerdown", (e) => {
    frame.setPointerCapture(e.pointerId);
    fromEvent(e);
  });
  frame.addEventListener("pointermove", (e) => e.buttons && fromEvent(e));
  handle.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 10 : 2;
    if (e.key === "ArrowLeft") setSplit((split -= step));
    if (e.key === "ArrowRight") setSplit((split += step));
  });

  const select = (i: number) => {
    const v = data.compare[i];
    photo.src = `${base}${v.photo}`;
    render.src = `${base}${v.render}`;
    caption.textContent = `Held-out view ${v.name}: ${v.psnr.toFixed(1)} dB PSNR between photo and render.`;
    picker.querySelectorAll("button").forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));
  };
  data.compare.forEach((v, i) => {
    const b = document.createElement("button");
    b.setAttribute("aria-label", `View ${v.name}`);
    const t = document.createElement("img");
    t.src = `${base}${v.render}`;
    t.alt = "";
    t.loading = "lazy";
    b.append(t);
    b.addEventListener("click", () => select(i));
    picker.append(b);
  });
  select(0);
}

// ---------------------------------------------------- profile chart

function profileChart(data: StoryData) {
  const host = $<HTMLElement>("#profile-chart");
  const max = Math.max(...data.profile.map((p) => p.ms));
  const rows = data.profile
    .map(
      (p) => `
      <div class="bar-row" tabindex="0" aria-label="${p.label}: ${p.ms.toFixed(0)} milliseconds per step">
        <span class="bar-label">${p.label}</span>
        <span class="bar-track"><span class="bar" style="width:${(p.ms / max) * 100}%"></span><span class="bar-value">${p.ms.toFixed(0)} ms</span></span>
        <span class="bar-tip" role="tooltip">${p.detail}</span>
      </div>`,
    )
    .join("");
  host.innerHTML = `
    <div class="bars">${rows}</div>
    <figcaption>${data.profile_note}</figcaption>
    <div class="sr-only"><table><caption>Training step time</caption>
      <tr><th>Version</th><th>ms per step</th></tr>
      ${data.profile.map((p) => `<tr><td>${p.label}</td><td>${p.ms.toFixed(1)}</td></tr>`).join("")}
    </table></div>`;
}

// ------------------------------------------------------------- gallery

function gallery(data: StoryData) {
  const host = $<HTMLElement>("#gallery");
  if (!data.scenes?.length) {
    $<HTMLElement>("#scenes").hidden = true;
    return;
  }
  for (const s of data.scenes) {
    const a = document.createElement("a");
    a.href = `viewer.html#${s.id}`;
    const img = document.createElement("img");
    img.src = `${base}${s.thumb}`;
    img.alt = `${s.title}, rendered by splatforge`;
    img.loading = "lazy";
    const title = document.createElement("span");
    title.className = "g-title";
    title.textContent = s.title;
    const meta = document.createElement("span");
    meta.className = "g-meta";
    meta.textContent = `${s.dataset}, ${(s.splats / 1e6).toFixed(2)} million splats, ${s.psnr.toFixed(2)} dB`;
    a.append(img, title, meta);
    host.append(a);
  }
}

// ------------------------------------------------------------- results

function results(data: StoryData) {
  const t = $<HTMLTableElement>("#results-table");
  const f2 = (x: number) => x.toFixed(2);
  const f3 = (x: number) => x.toFixed(3);
  const f3n = (x: number | null | undefined) => (x == null ? "n/a" : x.toFixed(3));
  t.innerHTML = `
    <thead>
      <tr class="group"><th></th><th colspan="3">splatforge</th><th colspan="3">Original paper</th><th colspan="4"></th></tr>
      <tr><th scope="col">Scene</th><th scope="col">PSNR</th><th scope="col">SSIM</th><th scope="col">LPIPS</th>
        <th scope="col">PSNR</th><th scope="col">SSIM</th><th scope="col">LPIPS</th>
        <th scope="col">LPIPS, [-1, 1] inputs</th>
        <th scope="col">Training</th><th scope="col">Splats</th><th scope="col">Download</th></tr>
    </thead>
    <tbody>
      ${data.results
        .map(
          (r) => `<tr>
        <td>${r.scene}<span class="scene-set">${r.dataset}</span></td>
        <td data-label="PSNR">${f2(r.psnr)}</td><td data-label="SSIM">${f3(r.ssim)}</td>
        <td data-label="LPIPS">${f3n(r.lpips_paper)}</td>
        <td class="paper" data-label="Paper PSNR">${f2(r.paper_psnr)}</td>
        <td class="paper" data-label="Paper SSIM">${f3(r.paper_ssim)}</td>
        <td class="paper" data-label="Paper LPIPS">${f3n(r.paper_lpips)}</td>
        <td data-label="LPIPS, [-1, 1] inputs">${f3(r.lpips)}</td>
        <td data-label="Training">${Math.round(r.minutes)} min</td>
        <td data-label="Splats">${(r.splats / 1e6).toFixed(2)}M</td>
        <td data-label="Download">${r.mb.toFixed(1)} MB</td>
      </tr>`,
        )
        .join("")}
    </tbody>`;
  $<HTMLElement>("#results-note").textContent = data.results_note;
}

// ---------------------------------------------------------------- main

async function main() {
  const data = await getJson<StoryData>(`${base}story/data.json`);
  fill("splats", words(data.hero.splats));
  fill("photos", String(data.hero.photos));
  fill("compression", String(Math.round(data.compression)));
  hero(data);
  ask(data).catch((e) => console.error(e));
  timelapse(data);
  compare(data);
  profileChart(data);
  gallery(data);
  results(data);
}

main();
