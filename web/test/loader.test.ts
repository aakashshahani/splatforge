// The scene loader against a small scene written by scripts/make_web_fixture.py, with the
// numbers Python reads from the same bytes.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { afterEach, mock, test } from "node:test";
import { gunzipSync } from "node:zlib";
import { loadScene, type SceneHeader } from "../src/loader.ts";

const file = (name: string) => readFileSync(new URL(`./fixtures/${name}`, import.meta.url));
const zipped = file("scene.sfg.gz");
const plain = gunzipSync(zipped);
const want = JSON.parse(file("scene.json").toString());

/** Answer fetch with these bytes, `size` at a time. */
function serve(bytes: Uint8Array, size = bytes.length, { hang = false, status = 200 } = {}) {
  let at = 0;
  const body = new ReadableStream<Uint8Array>({
    pull(ctl) {
      if (at < bytes.length) ctl.enqueue(new Uint8Array(bytes.subarray(at, (at += size))));
      else if (!hang) ctl.close();
      else return new Promise(() => {}); // the connection stays open and says nothing
    },
  });
  mock.method(globalThis, "fetch", async () => new Response(body, { status }));
}

async function load() {
  const got = { header: null as SceneHeader | null, ranges: [] as number[], words: [] as number[], progress: [] as number[] };
  await loadScene("scene", {
    onHeader: (h) => { got.header = h; },
    onChunks: (first, headers, words) => {
      assert.equal(first, got.words.length / (256 * 5), "chunks arrive in order, none twice");
      got.ranges.push(...headers);
      got.words.push(...words);
    },
    onProgress: (f) => got.progress.push(f),
  });
  return got;
}

/** The scene with one header field (a u32 at `offset`) changed. */
function withHeader(offset: number, value: number) {
  const bytes = new Uint8Array(plain);
  new DataView(bytes.buffer).setUint32(offset, value, true);
  return bytes;
}

afterEach(() => mock.restoreAll());

for (const [name, bytes, size] of [
  ["gzipped", zipped, zipped.length],
  ["already unzipped by the server", plain, plain.length],
  ["in pieces that split every field", plain, 7],
  ["gzipped, one byte at a time", zipped, 1],
] as const) {
  test(`reads what Python wrote: ${name}`, async () => {
    serve(bytes, size);
    const { header, ranges, words, progress } = await load();
    const { codebook, ...rest } = header!;
    assert.deepEqual(rest, { splats: want.splats, chunks: want.chunks, shDegree: want.shDegree, restDim: want.restDim });
    assert.deepEqual([...codebook], want.codebook);
    assert.deepEqual(ranges, want.ranges);
    assert.deepEqual(words, want.words);
    assert.equal(progress.at(-1), 1);
    assert.deepEqual(progress, [...progress].sort((a, b) => a - b), "progress never goes back");
  });
}

for (const [name, bytes, reason] of [
  ["a format version this viewer doesn't know", withHeader(4, 2), /bad-format/],
  ["another kind of file", new TextEncoder().encode("<!doctype html><title>Not found</title>"), /bad-format/],
  ["a chunk count that doesn't fit the splats", withHeader(12, 9), /bad-format/],
  ["an impossible codebook size", withHeader(20, 1 << 20), /bad-format/],
  ["an empty file", new Uint8Array(0), /bad-format/],
  ["a download cut short", plain.subarray(0, plain.length - 1), /truncated/],
] as const) {
  test(`refuses ${name}`, async () => {
    serve(bytes);
    await assert.rejects(load(), reason);
  });
}

test("says which status a missing scene answered with", async () => {
  serve(new Uint8Array(1), 1, { status: 404 });
  await assert.rejects(load(), /load-failed:404/);
});

test("gives up on a connection that goes quiet", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  serve(plain.subarray(0, 3000), 3000, { hang: true });
  const failed = assert.rejects(load(), /stalled/);
  for (let i = 0; i < 20; i++) await new Promise((r) => setImmediate(r)); // let it read what there is
  mock.timers.tick(30_000);
  await failed;
  mock.timers.reset();
});
