// Stable LSD radix sort of (key, value) pairs, 8 bits per pass.
//
// Each pass: histogram per block -> exclusive scan of the digit-major histogram ->
// stable scatter. A block is 1024 keys (256 threads x 4). The scatter ranks keys inside
// each 256-key slice with per-digit bitmasks: every thread sets its bit in its digit's
// 256-bit mask, and its rank is the popcount of the bits below it. That keeps equal keys
// in input order, which the LSD scheme needs.
//
// The element count is only known on the GPU (preprocess appends visible splats with an
// atomic), so `setup` turns it into indirect dispatch sizes and draw arguments.

struct Info {
  count: u32,
  num_blocks: u32,
  pad0: u32,
  pad1: u32,
};

struct PassParams {
  shift: u32,
};

const WG = 256u;
const PER_THREAD = 4u;
const BLOCK = 1024u;  // WG * PER_THREAD
const BINS = 256u;

@group(0) @binding(0) var<storage, read_write> info: Info;
@group(0) @binding(1) var<storage, read> keys_in: array<u32>;
@group(0) @binding(2) var<storage, read> vals_in: array<u32>;
@group(0) @binding(3) var<storage, read_write> keys_out: array<u32>;
@group(0) @binding(4) var<storage, read_write> vals_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> hist: array<u32>;
@group(0) @binding(6) var<storage, read_write> sums: array<u32>;
@group(0) @binding(7) var<storage, read_write> indirect: array<u32>;
@group(1) @binding(0) var<uniform> pass_params: PassParams;

// ---------------------------------------------------------------------------- setup

@compute @workgroup_size(1)
fn setup() {
  let n = info.count;
  let blocks = (n + BLOCK - 1u) / BLOCK;
  info.num_blocks = blocks;
  // [0..3) histogram / scatter dispatch, [3..6) scan dispatch, [6..10) draw arguments
  indirect[0] = max(blocks, 1u); indirect[1] = 1u; indirect[2] = 1u;
  indirect[3] = max((blocks * BINS + BLOCK - 1u) / BLOCK, 1u); indirect[4] = 1u; indirect[5] = 1u;
  indirect[6] = 4u; indirect[7] = n; indirect[8] = 0u; indirect[9] = 0u;
}

// ------------------------------------------------------------------------ histogram

var<workgroup> local_hist: array<atomic<u32>, BINS>;

@compute @workgroup_size(WG)
fn histogram(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) t: u32) {
  atomicStore(&local_hist[t], 0u);
  workgroupBarrier();
  let n = info.count;
  let base = wid.x * BLOCK;
  for (var k = 0u; k < PER_THREAD; k++) {
    let i = base + k * WG + t;
    if (i < n) {
      atomicAdd(&local_hist[(keys_in[i] >> pass_params.shift) & 255u], 1u);
    }
  }
  workgroupBarrier();
  // digit-major layout: all blocks' counts for digit 0, then digit 1, ...
  hist[t * info.num_blocks + wid.x] = atomicLoad(&local_hist[t]);
}

// ----------------------------------------------------------------------------- scan

var<workgroup> scan_tmp: array<u32, WG>;

// exclusive scan of 4 values per thread across the workgroup; returns the block total
fn scan_block(vals: ptr<function, array<u32, 4>>, t: u32) -> u32 {
  var run = 0u;
  for (var k = 0u; k < PER_THREAD; k++) {
    let v = (*vals)[k];
    (*vals)[k] = run;
    run += v;
  }
  scan_tmp[t] = run;
  workgroupBarrier();
  // Hillis-Steele inclusive scan over the per-thread totals
  for (var off = 1u; off < WG; off <<= 1u) {
    var add = 0u;
    if (t >= off) { add = scan_tmp[t - off]; }
    workgroupBarrier();
    scan_tmp[t] += add;
    workgroupBarrier();
  }
  let exclusive = scan_tmp[t] - run;
  for (var k = 0u; k < PER_THREAD; k++) { (*vals)[k] += exclusive; }
  let total = scan_tmp[WG - 1u];
  workgroupBarrier();
  return total;
}

@compute @workgroup_size(WG)
fn scan_local(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) t: u32) {
  let len = info.num_blocks * BINS;
  let base = wid.x * BLOCK + t * PER_THREAD;
  var v: array<u32, 4>;
  for (var k = 0u; k < PER_THREAD; k++) {
    let i = base + k;
    v[k] = select(0u, hist[i], i < len);
  }
  let total = scan_block(&v, t);
  for (var k = 0u; k < PER_THREAD; k++) {
    let i = base + k;
    if (i < len) { hist[i] = v[k]; }
  }
  if (t == 0u) { sums[wid.x] = total; }
}

@compute @workgroup_size(WG)
fn scan_sums(@builtin(local_invocation_index) t: u32) {
  let len = (info.num_blocks * BINS + BLOCK - 1u) / BLOCK;
  var v: array<u32, 4>;
  for (var k = 0u; k < PER_THREAD; k++) {
    let i = t * PER_THREAD + k;
    v[k] = select(0u, sums[i], i < len);
  }
  _ = scan_block(&v, t);
  for (var k = 0u; k < PER_THREAD; k++) {
    let i = t * PER_THREAD + k;
    if (i < len) { sums[i] = v[k]; }
  }
}

@compute @workgroup_size(WG)
fn scan_add(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) t: u32) {
  let len = info.num_blocks * BINS;
  let add = sums[wid.x];
  for (var k = 0u; k < PER_THREAD; k++) {
    let i = wid.x * BLOCK + t * PER_THREAD + k;
    if (i < len) { hist[i] += add; }
  }
}

// -------------------------------------------------------------------------- scatter

var<workgroup> masks: array<atomic<u32>, 2048>;  // 256 digits x 256 bits
var<workgroup> offsets: array<u32, BINS>;

@compute @workgroup_size(WG)
fn scatter(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = info.count;
  offsets[t] = hist[t * info.num_blocks + wid.x];
  let word = t >> 5u;
  let bit = 1u << (t & 31u);

  for (var k = 0u; k < PER_THREAD; k++) {
    for (var m = 0u; m < 8u; m++) { atomicStore(&masks[t * 8u + m], 0u); }
    workgroupBarrier();

    let i = wid.x * BLOCK + k * WG + t;
    let valid = i < n;
    var key = 0u;
    var digit = 0u;
    if (valid) {
      key = keys_in[i];
      digit = (key >> pass_params.shift) & 255u;
      atomicOr(&masks[digit * 8u + word], bit);
    }
    workgroupBarrier();

    if (valid) {
      var rank = 0u;
      for (var m = 0u; m < word; m++) { rank += countOneBits(atomicLoad(&masks[digit * 8u + m])); }
      rank += countOneBits(atomicLoad(&masks[digit * 8u + word]) & (bit - 1u));
      let dst = offsets[digit] + rank;
      keys_out[dst] = key;
      vals_out[dst] = vals_in[i];
    }
    workgroupBarrier();

    // advance this digit's write cursor by how many keys it had in this slice
    var c = 0u;
    for (var m = 0u; m < 8u; m++) { c += countOneBits(atomicLoad(&masks[t * 8u + m])); }
    offsets[t] += c;
    workgroupBarrier();
  }
}
