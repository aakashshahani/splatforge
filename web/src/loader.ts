// Streams a gzipped .sfg scene and hands complete chunks to the renderer as they arrive.
// See splatforge/webformat.py for the layout.

const VERSION = 1;
const CHUNK = 256;
const CHUNK_HEADER_BYTES = 72;
const CHUNK_BYTES = CHUNK_HEADER_BYTES + CHUNK * 20;

export interface SceneHeader {
  splats: number;
  chunks: number;
  shDegree: number;
  restDim: number;
  codebook: Float32Array<ArrayBuffer>;
}

export interface LoadCallbacks {
  onHeader(h: SceneHeader): void;
  onChunks(first: number, headers: Float32Array<ArrayBuffer>, words: Uint32Array<ArrayBuffer>): void;
  onProgress(fraction: number): void;
}

function halfToFloat(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -1 : 1) * Infinity;
  return (s ? -1 : 1) * 2 ** (e - 15) * (1 + f / 1024);
}

const STALL_MS = 30_000;

/** `next`, or an error if nothing arrives: a connection can go quiet without closing. */
function orStalled<T>(next: Promise<T>): Promise<T> {
  let timer = 0;
  const stalled = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error("stalled")), STALL_MS) as unknown as number;
  });
  return Promise.race([next, stalled]).finally(() => clearTimeout(timer));
}

export async function loadScene(url: string, cb: LoadCallbacks, signal?: AbortSignal) {
  const res = await fetch(url, { signal });
  if (!res.ok || !res.body) throw new Error(`load-failed:${res.status}`);

  // Servers may or may not have already undone the gzip (Content-Encoding), so look at the
  // bytes: inflate only if they still start with the gzip magic number.
  const raw = res.body.getReader();
  let head = new Uint8Array(0);
  let ended = false;
  while (head.byteLength < 2 && !ended) {
    const { done, value } = await orStalled(raw.read());
    ended = done;
    if (value) head = new Uint8Array([...head, ...value]);
  }
  const replay = new ReadableStream<Uint8Array>({
    start(ctl) {
      if (head.byteLength) ctl.enqueue(head);
      if (ended) ctl.close();
    },
    async pull(ctl) {
      const { done, value } = await raw.read();
      if (value) ctl.enqueue(value);
      if (done) ctl.close();
    },
    cancel(reason) {
      return raw.cancel(reason);
    },
  });
  const gzipped = head[0] === 0x1f && head[1] === 0x8b;
  const inflate = new DecompressionStream("gzip") as unknown as TransformStream<Uint8Array, Uint8Array>;
  const reader = (gzipped ? replay.pipeThrough(inflate) : replay).getReader();

  let buf: Uint8Array<ArrayBuffer> = new Uint8Array(1 << 20);
  let len = 0;
  let header: SceneHeader | null = null;
  let dataStart = 0;
  let nextChunk = 0;

  const append = (bytes: Uint8Array) => {
    if (len + bytes.byteLength > buf.byteLength) {
      const grown = new Uint8Array(Math.max(buf.byteLength * 2, len + bytes.byteLength));
      grown.set(buf.subarray(0, len));
      buf = grown;
    }
    buf.set(bytes, len);
    len += bytes.byteLength;
  };

  const tryHeader = () => {
    if (len < 24) return;
    const dv = new DataView(buf.buffer, buf.byteOffset, len);
    const magic = String.fromCharCode(buf[0], buf[1], buf[2], buf[3]);
    if (magic !== "SFG1" || dv.getUint32(4, true) !== VERSION) throw new Error("bad-format");
    const splats = dv.getUint32(8, true);
    const chunks = dv.getUint32(12, true);
    const shDegree = dv.getUint32(16, true);
    const k = dv.getUint32(20, true);
    if (shDegree > 3 || k > 65536 || chunks !== Math.ceil(splats / CHUNK)) throw new Error("bad-format");
    const restDim = 3 * ((shDegree + 1) ** 2 - 1);
    const cbBytes = k * restDim * 2;
    const start = 24 + cbBytes + ((4 - (cbBytes % 4)) % 4);
    if (len < start) return;
    const codebook = new Float32Array(k * restDim);
    for (let i = 0; i < codebook.length; i++) codebook[i] = halfToFloat(dv.getUint16(24 + 2 * i, true));
    header = { splats, chunks, shDegree, restDim: k ? restDim : 0, codebook };
    dataStart = start;
    cb.onHeader(header);
  };

  const drainChunks = () => {
    if (!header) return;
    const available = Math.min(Math.floor((len - dataStart) / CHUNK_BYTES), header.chunks - nextChunk);
    if (available <= 0) return;
    const headers = new Float32Array(available * 18);
    const words = new Uint32Array(available * CHUNK * 5);
    // copy out of the byte buffer (chunks are not 4-byte aligned relative to the stream start)
    const bytes = buf.slice(dataStart, dataStart + available * CHUNK_BYTES);
    const dv = new DataView(bytes.buffer);
    for (let c = 0; c < available; c++) {
      const base = c * CHUNK_BYTES;
      for (let j = 0; j < 18; j++) headers[c * 18 + j] = dv.getFloat32(base + 4 * j, true);
      const w = new Uint32Array(bytes.buffer, base + CHUNK_HEADER_BYTES, CHUNK * 5);
      words.set(w, c * CHUNK * 5);
    }
    cb.onChunks(nextChunk, headers, words);
    nextChunk += available;
    // keep the leftover partial chunk
    const used = dataStart + available * CHUNK_BYTES;
    buf.copyWithin(0, used, len);
    len -= used;
    dataStart = 0;
  };

  for (;;) {
    const { done, value } = await orStalled(reader.read());
    if (value) {
      append(value);
      if (!header) tryHeader();
      drainChunks();
      if (header) cb.onProgress(nextChunk / (header as SceneHeader).chunks);
    }
    if (done) break;
  }
  const h = header as SceneHeader | null;
  if (!h) throw new Error("bad-format");
  if (nextChunk < h.chunks) throw new Error("truncated");
  cb.onProgress(1);
}
