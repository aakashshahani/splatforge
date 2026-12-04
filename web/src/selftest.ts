// GPU radix sort self-test: open the viewer with ?selftest and read the console.
import { SplatRenderer } from "./renderer";

export async function runSelfTest(renderer: SplatRenderer) {
  const sizes = [1, 255, 1024, 1025, 70_001, 1_000_000];
  renderer.allocate({ splats: 0, chunks: Math.ceil(sizes[sizes.length - 1] / 256), shDegree: 0, restDim: 0, codebook: new Float32Array(0) });
  let ok = true;
  for (const n of sizes) {
    // 16-bit keys with many duplicates, so stability is actually exercised
    const keys = new Uint32Array(n);
    for (let i = 0; i < n; i++) keys[i] = (Math.random() * 65536) >>> 0;
    const t0 = performance.now();
    const [k, v] = await renderer.debugSort(keys);
    const ms = performance.now() - t0;
    let sorted = true;
    let stable = true;
    const seen = new Uint8Array(n);
    let perm = true;
    for (let i = 0; i < n; i++) {
      if (seen[v[i]]) perm = false;
      seen[v[i]] = 1;
      if (keys[v[i]] !== k[i]) perm = false;
      if (i && k[i - 1] > k[i]) sorted = false;
      if (i && k[i - 1] === k[i] && v[i - 1] > v[i]) stable = false;
    }
    const pass = sorted && stable && perm;
    ok &&= pass;
    console.log(`[selftest] n=${n} sorted=${sorted} stable=${stable} permutation=${perm} (${ms.toFixed(1)} ms incl. readback)`);
  }
  console.log(`[selftest] ${ok ? "PASS" : "FAIL"}`);
}
