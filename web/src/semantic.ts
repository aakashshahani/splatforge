// Text search over a scene: every splat carries a code into a small codebook of CLIP
// image embeddings (see scripts/build_semantic.py). A query is embedded with CLIP's
// text tower and scored against each code with LERF-style relevancy.

import { getJson } from "./net";

export interface Suggestion {
  label: string;
  embedding: number[];
}

interface Meta {
  model: string;
  temperature: number;
  threshold: number;
  negatives: number[][];
  suggestions: Suggestion[];
}

export interface Scored {
  scores: Float32Array<ArrayBuffer>;
  best: number;
  coverage: number; // share of splats above the threshold
}

function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 31;
  const f = h & 1023;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}

async function fetchBytes(url: string): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`load-failed:${res.status}`);
  const raw = new Uint8Array(await res.arrayBuffer());
  if (raw[0] !== 0x1f || raw[1] !== 0x8b) return raw; // already inflated by the server
  const inflated = new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(inflated).arrayBuffer());
}

export class SceneSearch {
  readonly threshold: number;
  readonly suggestions: Suggestion[];
  private constructor(
    private meta: Meta,
    private codebook: Float32Array, // (K, 512), the last code is the all-zero "unseen" code
    readonly numCodes: number,
    readonly codes: Uint16Array,
    private counts: Float32Array,
  ) {
    this.threshold = meta.threshold;
    this.suggestions = meta.suggestions;
  }

  static async load(dir: string): Promise<SceneSearch> {
    const [meta, bytes] = await Promise.all([
      getJson<Meta>(`${dir}/semantic.json`),
      fetchBytes(`${dir}/semantic.bin.gz`),
    ]);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (String.fromCharCode(...bytes.subarray(0, 4)) !== "SFS1") throw new Error("bad-semantic");
    const count = dv.getUint32(8, true);
    const k = dv.getUint32(12, true);
    const dim = dv.getUint32(16, true);
    const codebook = new Float32Array(k * dim);
    let off = 20;
    for (let i = 0; i < codebook.length; i++, off += 2) codebook[i] = halfToFloat(dv.getUint16(off, true));
    const codes = new Uint16Array(count);
    for (let i = 0; i < count; i++, off += 2) codes[i] = dv.getUint16(off, true);
    const counts = new Float32Array(k);
    for (const c of codes) counts[Math.min(c, k - 1)]++;
    counts[k - 1] = 0; // unseen splats never count toward coverage
    return new SceneSearch(meta, codebook, k, codes, counts);
  }

  /** Relevancy of every code to a unit query embedding. */
  score(query: ArrayLike<number>): Scored {
    const k = this.numCodes;
    const t = this.meta.temperature;
    const negs = this.meta.negatives;
    const scores = new Float32Array(k);
    let best = 0;
    let hit = 0;
    let total = 0;
    for (let c = 0; c < k - 1; c++) {
      const base = c * 512;
      let q = 0;
      const n = new Float64Array(negs.length);
      for (let d = 0; d < 512; d++) {
        const f = this.codebook[base + d];
        q += f * query[d];
        for (let j = 0; j < negs.length; j++) n[j] += f * negs[j][d];
      }
      let r = 1;
      for (let j = 0; j < negs.length; j++) r = Math.min(r, 1 / (1 + Math.exp((n[j] - q) / t)));
      scores[c] = r;
      best = Math.max(best, r);
      total += this.counts[c];
      if (r > this.threshold) hit += this.counts[c];
    }
    scores[k - 1] = 0;
    return { scores, best, coverage: total ? hit / total : 0 };
  }
}

// ---- free-text queries: CLIP's text tower, run in the browser, loaded on first use ----

type Embed = (text: string) => Promise<Float32Array>;
let encoder: Promise<Embed> | null = null;

export function textEncoder(onProgress?: (fraction: number) => void): Promise<Embed> {
  encoder ??= (async () => {
    const { AutoTokenizer, CLIPTextModelWithProjection } = await import("@huggingface/transformers");
    const id = "Xenova/clip-vit-base-patch16";
    const files = new Map<string, [number, number]>();
    const progress_callback = (p: { status: string; file?: string; loaded?: number; total?: number }) => {
      if (p.status === "progress" && p.file && p.total) {
        files.set(p.file, [p.loaded ?? 0, p.total]);
        let loaded = 0;
        let total = 0;
        for (const [l, t] of files.values()) {
          loaded += l;
          total += t;
        }
        onProgress?.(loaded / total);
      }
    };
    const [tokenizer, model] = await Promise.all([
      AutoTokenizer.from_pretrained(id, { progress_callback }),
      CLIPTextModelWithProjection.from_pretrained(id, { dtype: "q8", progress_callback }),
    ]);
    return async (text: string) => {
      const inputs = tokenizer([text], { padding: true, truncation: true });
      const { text_embeds } = await model(inputs);
      const v = text_embeds.data as Float32Array;
      let norm = 0;
      for (const x of v) norm += x * x;
      norm = Math.sqrt(norm) || 1;
      return v.map((x) => x / norm);
    };
  })();
  encoder.catch(() => (encoder = null));
  return encoder;
}
