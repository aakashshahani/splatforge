import preprocessSrc from "./shaders/preprocess.wgsl?raw";
import renderSrc from "./shaders/render.wgsl?raw";
import sortSrc from "./shaders/sort.wgsl?raw";
import linesSrc from "./shaders/lines.wgsl?raw";
import type { SceneHeader } from "./loader";

// 1024 block sums (sort.wgsl scan_sums) x 4096 keys per sum
export const MAX_SORT_KEYS = 4_194_304;

export const SPLAT_WORDS = 5;
export const CHUNK = 256;
const CHUNK_FLOATS = 18;

export interface FrameParams {
  view: Float32Array<ArrayBuffer>; // 16 floats, column-major world -> camera
  campos: [number, number, number];
  focal: [number, number];
  principal: [number, number];
  viewport: [number, number];
  shDegree: number;
  mode: number;
  time: number;
  near: number;
  far: number;
  splatScale: number;
  depthRange: [number, number];
  searchMix?: number;
  searchThreshold?: number;
  linesMix?: number;
  cullOpacity?: number;
}

/** GPU-driven splat renderer: preprocess -> radix sort -> instanced draw, every frame. */
export class SplatRenderer {
  readonly device: GPUDevice;
  private context: GPUCanvasContext;
  private format: GPUTextureFormat;

  private uniforms: GPUBuffer;
  private packed!: GPUBuffer;
  private chunks!: GPUBuffer;
  private semantic!: GPUBuffer;
  private numChunks = 0;
  private codebook!: GPUBuffer;
  private splats!: GPUBuffer;
  private keys: GPUBuffer[] = [];
  private vals: GPUBuffer[] = [];
  private hist!: GPUBuffer;
  private sums!: GPUBuffer;
  private info!: GPUBuffer;
  private indirect!: GPUBuffer;
  private passParams: GPUBuffer[] = [];

  private preprocessPipe!: GPUComputePipeline;
  private sortPipes!: Record<string, GPUComputePipeline>;
  private renderPipe!: GPURenderPipeline;
  private preprocessBG!: GPUBindGroup;
  private sortBG!: Record<string, GPUBindGroup[]>;
  private passBG!: GPUBindGroup[][];
  private renderBG!: GPUBindGroup;
  private linePipe: GPURenderPipeline | null = null;
  private lineBG: GPUBindGroup | null = null;
  private lineBuf: GPUBuffer | null = null;
  private lineVerts = 0;

  capacity = 0;
  loaded = 0;
  private uniformData = new ArrayBuffer(160);

  constructor(device: GPUDevice, context: GPUCanvasContext, format: GPUTextureFormat) {
    this.device = device;
    this.context = context;
    this.format = format;
    this.uniforms = device.createBuffer({
      size: this.uniformData.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  static async create(canvas: HTMLCanvasElement): Promise<SplatRenderer> {
    if (!navigator.gpu) throw new Error("no-webgpu");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("no-adapter");
    const device = await adapter.requestDevice({
      // ask for the adapter's real buffer limits: the defaults (128 MB bindings) cap a
      // scene at about four million splats, and some laptops allow far more
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
        maxStorageBuffersPerShaderStage: Math.min(10, adapter.limits.maxStorageBuffersPerShaderStage),
      },
    });
    device.addEventListener("uncapturederror", (e) => {
      console.error("WebGPU error:", (e as GPUUncapturedErrorEvent).error.message);
    });
    device.lost.then((info) => {
      if (info.reason !== "destroyed") console.error(`WebGPU device lost: ${info.message}`);
    });
    const context = canvas.getContext("webgpu");
    if (!context) throw new Error("no-context");
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: "opaque" });
    return new SplatRenderer(device, context, format);
  }

  get maxSplats(): number {
    // the largest per-splat storage buffer is the 32-byte screen-space record. The radix
    // sort also has a ceiling: its block sums fit 1024 entries, one per 4096 keys, so it
    // handles at most 4,194,304 splats however big the GPU's buffers are.
    return Math.min(Math.floor(this.device.limits.maxStorageBufferBindingSize / 32), MAX_SORT_KEYS);
  }

  /** Allocate everything for a scene once its header is known. */
  allocate(header: SceneHeader) {
    const d = this.device;
    const n = header.chunks * CHUNK;
    if (n > this.maxSplats) throw new Error("too-big");
    this.capacity = n;
    this.loaded = 0;
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const buf = (size: number, usage = storage) =>
      d.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage });

    this.packed = buf(n * SPLAT_WORDS * 4);
    // quantization ranges for every chunk, followed by each chunk's arrival time
    this.numChunks = header.chunks;
    this.chunks = buf(header.chunks * (CHUNK_FLOATS + 1) * 4);
    d.queue.writeBuffer(this.chunks, header.chunks * CHUNK_FLOATS * 4,
      new Float32Array(header.chunks).fill(1e9));
    this.semantic = buf(16); // no search data yet: K = 0
    this.codebook = buf(header.codebook.byteLength);
    if (header.codebook.byteLength) d.queue.writeBuffer(this.codebook, 0, header.codebook);
    this.splats = buf(n * 32);
    const rw = storage | GPUBufferUsage.COPY_SRC;
    this.keys = [buf(n * 4, rw), buf(n * 4, rw)];
    this.vals = [buf(n * 4, rw), buf(n * 4, rw)];
    const blocks = Math.ceil(n / 1024);
    this.hist = buf(blocks * 256 * 4);
    this.sums = buf(1024 * 4);
    this.info = buf(16, storage | GPUBufferUsage.COPY_SRC);
    this.indirect = buf(64, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);
    // keys are 16-bit log depths, so two 8-bit radix passes are enough
    this.passParams = [0, 8].map((shift) => {
      const b = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      d.queue.writeBuffer(b, 0, new Uint32Array([shift, 0, 0, 0]));
      return b;
    });

    this.buildPipelines(header.restDim);
  }

  private buildPipelines(restDim: number) {
    const d = this.device;
    const pre = d.createShaderModule({ code: preprocessSrc, label: "preprocess" });
    this.preprocessPipe = d.createComputePipeline({
      layout: "auto",
      compute: { module: pre, entryPoint: "main", constants: { CODEBOOK_STRIDE: restDim } },
    });
    this.preprocessBG = d.createBindGroup({
      layout: this.preprocessPipe.getBindGroupLayout(0),
      entries: [
        this.uniforms, this.packed, this.chunks, this.semantic, this.codebook,
        this.splats, this.keys[0], this.vals[0], this.info,
      ].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });

    const sort = d.createShaderModule({ code: sortSrc, label: "sort" });
    const names = ["setup", "histogram", "scan_local", "scan_sums", "scan_add", "scatter"];
    this.sortPipes = Object.fromEntries(
      names.map((entryPoint) => [
        entryPoint,
        d.createComputePipeline({ layout: "auto", compute: { module: sort, entryPoint } }),
      ]),
    );
    // bindings each entry point uses (auto layouts only contain those)
    // "auto" layouts only contain the bindings an entry point actually touches, so every
    // bind group has to list exactly those (getting this wrong fails validation silently
    // until the first dispatch; it bit me once with the histogram pass)
    const uses: Record<string, number[]> = {
      setup: [0, 7],
      histogram: [0, 1, 5],
      scan_local: [0, 5, 6],
      scan_sums: [0, 6],
      scan_add: [0, 5, 6],
      scatter: [0, 1, 2, 3, 4, 5],
    };
    // ping-pong: pass 0 reads A writes B, pass 1 reads B writes A
    this.sortBG = {};
    for (const name of names) {
      this.sortBG[name] = [0, 1].map((p) => {
        const res: Record<number, GPUBuffer> = {
          0: this.info, 1: this.keys[p], 2: this.vals[p], 3: this.keys[1 - p],
          4: this.vals[1 - p], 5: this.hist, 6: this.sums, 7: this.indirect,
        };
        return d.createBindGroup({
          layout: this.sortPipes[name].getBindGroupLayout(0),
          entries: uses[name].map((binding) => ({ binding, resource: { buffer: res[binding] } })),
        });
      });
    }
    this.passBG = ["histogram", "scatter"].map((name) =>
      this.passParams.map((buffer) =>
        d.createBindGroup({
          layout: this.sortPipes[name].getBindGroupLayout(1),
          entries: [{ binding: 0, resource: { buffer } }],
        }),
      ),
    );

    const rmod = d.createShaderModule({ code: renderSrc, label: "render" });
    this.renderPipe = d.createRenderPipeline({
      layout: "auto",
      vertex: { module: rmod, entryPoint: "vs" },
      fragment: {
        module: rmod,
        entryPoint: "fs",
        targets: [
          {
            format: this.format,
            blend: {
              color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
            },
          },
        ],
      },
      primitive: { topology: "triangle-strip" },
    });
    this.renderBG = d.createBindGroup({
      layout: this.renderPipe.getBindGroupLayout(0),
      entries: [this.uniforms, this.splats, this.vals[0], this.info].map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    });
  }

  /**
   * Attach per-splat semantic codes (one u16 per file slot). Scores for each code are
   * written separately with setScores, so a new query never re-uploads the codes.
   */
  setSemantic(codes: Uint16Array, numCodes: number) {
    const words = new Uint32Array(1 + numCodes + Math.ceil(codes.length / 2));
    words[0] = numCodes;
    const packed = new Uint16Array(words.buffer, (1 + numCodes) * 4, codes.length);
    packed.set(codes);
    this.semantic.destroy();
    this.semantic = this.device.createBuffer({
      size: words.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.semantic, 0, words);
    this.preprocessBG = this.device.createBindGroup({
      layout: this.preprocessPipe.getBindGroupLayout(0),
      entries: [
        this.uniforms, this.packed, this.chunks, this.semantic, this.codebook,
        this.splats, this.keys[0], this.vals[0], this.info,
      ].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }

  setScores(scores: Float32Array<ArrayBuffer>) {
    this.device.queue.writeBuffer(this.semantic, 4, scores);
  }

  /** World-space line segments (xyz per vertex, pairs form segments) drawn over the splats. */
  setLines(points: Float32Array<ArrayBuffer>) {
    const d = this.device;
    if (!this.linePipe) {
      const mod = d.createShaderModule({ code: linesSrc, label: "lines" });
      const blend: GPUBlendState = {
        color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
        alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
      };
      this.linePipe = d.createRenderPipeline({
        layout: "auto",
        vertex: { module: mod, entryPoint: "vs" },
        fragment: { module: mod, entryPoint: "fs", targets: [{ format: this.format, blend }] },
        primitive: { topology: "line-list" },
      });
    }
    this.lineBuf?.destroy();
    this.lineBuf = d.createBuffer({
      size: Math.max(16, points.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    d.queue.writeBuffer(this.lineBuf, 0, points);
    this.lineVerts = points.length / 3;
    this.lineBG = d.createBindGroup({
      layout: this.linePipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniforms } },
        { binding: 1, resource: { buffer: this.lineBuf } },
      ],
    });
  }

  /** Upload streamed chunks: headers (18 floats each) and packed splat words. */
  upload(firstChunk: number, headers: Float32Array<ArrayBuffer>, words: Uint32Array<ArrayBuffer>, time: number) {
    const q = this.device.queue;
    const count = headers.length / CHUNK_FLOATS;
    q.writeBuffer(this.chunks, firstChunk * CHUNK_FLOATS * 4, headers);
    q.writeBuffer(this.packed, firstChunk * CHUNK * SPLAT_WORDS * 4, words);
    q.writeBuffer(this.chunks, (this.numChunks * CHUNK_FLOATS + firstChunk) * 4,
      new Float32Array(count).fill(time));
    this.loaded = Math.max(this.loaded, (firstChunk + count) * CHUNK);
  }

  frame(p: FrameParams, background: [number, number, number]) {
    const d = this.device;
    const f = new Float32Array(this.uniformData);
    const u = new Uint32Array(this.uniformData);
    // offsets follow the WGSL Uniforms struct (vec3 + u32 pack into one 16-byte slot)
    f.set(p.view, 0);
    f.set(p.campos, 16);
    u[19] = this.loaded;
    f.set(p.focal, 20);
    f.set(p.principal, 22);
    f.set(p.viewport, 24);
    u[26] = p.shDegree;
    u[27] = p.mode;
    f[28] = p.time;
    f[29] = p.near;
    f[30] = p.far;
    f[31] = p.splatScale;
    f.set(p.depthRange, 32);
    f[34] = p.searchMix ?? 0;
    f[35] = p.searchThreshold ?? 0.55;
    f[36] = p.linesMix ?? 0;
    f[37] = p.cullOpacity ?? 0;
    d.queue.writeBuffer(this.uniforms, 0, this.uniformData);

    const enc = d.createCommandEncoder();
    // The visible count only exists on the GPU (preprocess appends with an atomic), so the
    // sort and the draw are sized by indirect dispatch instead of a CPU readback, which
    // would stall every frame.
    if (this.info) enc.clearBuffer(this.info);
    if (this.loaded > 0) {
      const pass = enc.beginComputePass();
      pass.setPipeline(this.preprocessPipe);
      pass.setBindGroup(0, this.preprocessBG);
      pass.dispatchWorkgroups(Math.ceil(this.loaded / 256));

      this.encodeSort(pass);
      pass.end();
    }

    const view = this.context.getCurrentTexture().createView();
    const rp = enc.beginRenderPass({
      colorAttachments: [
        {
          view,
          clearValue: { r: background[0], g: background[1], b: background[2], a: 1 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });
    if (this.loaded > 0) {
      rp.setPipeline(this.renderPipe);
      rp.setBindGroup(0, this.renderBG);
      rp.drawIndirect(this.indirect, 24);
    }
    if ((p.linesMix ?? 0) > 0 && this.linePipe && this.lineBG) {
      rp.setPipeline(this.linePipe);
      rp.setBindGroup(0, this.lineBG);
      rp.draw(this.lineVerts);
    }
    rp.end();
    d.queue.submit([enc.finish()]);
  }

  private encodeSort(pass: GPUComputePassEncoder) {
    pass.setPipeline(this.sortPipes.setup);
    pass.setBindGroup(0, this.sortBG.setup[0]);
    pass.dispatchWorkgroups(1);

    for (let p2 = 0; p2 < 2; p2++) {
      pass.setPipeline(this.sortPipes.histogram);
      pass.setBindGroup(0, this.sortBG.histogram[p2]);
      pass.setBindGroup(1, this.passBG[0][p2]);
      pass.dispatchWorkgroupsIndirect(this.indirect, 0);

      pass.setPipeline(this.sortPipes.scan_local);
      pass.setBindGroup(0, this.sortBG.scan_local[p2]);
      pass.dispatchWorkgroupsIndirect(this.indirect, 12);
      pass.setPipeline(this.sortPipes.scan_sums);
      pass.setBindGroup(0, this.sortBG.scan_sums[p2]);
      pass.dispatchWorkgroups(1);
      pass.setPipeline(this.sortPipes.scan_add);
      pass.setBindGroup(0, this.sortBG.scan_add[p2]);
      pass.dispatchWorkgroupsIndirect(this.indirect, 12);

      pass.setPipeline(this.sortPipes.scatter);
      pass.setBindGroup(0, this.sortBG.scatter[p2]);
      pass.setBindGroup(1, this.passBG[1][p2]);
      pass.dispatchWorkgroupsIndirect(this.indirect, 0);
    }
  }

  /** Sort `keys` on the GPU with the same passes the renderer uses; returns (keys, vals). */
  async debugSort(keys: Uint32Array<ArrayBuffer>): Promise<[Uint32Array, Uint32Array]> {
    const d = this.device;
    const n = keys.length;
    if (n > this.capacity) throw new Error("debugSort: allocate a big enough scene first");
    d.queue.writeBuffer(this.keys[0], 0, keys);
    d.queue.writeBuffer(this.vals[0], 0, new Uint32Array(n).map((_, i) => i));
    d.queue.writeBuffer(this.info, 0, new Uint32Array([n, 0, 0, 0]));
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.encodeSort(pass);
    pass.end();
    const read = (src: GPUBuffer) => {
      const b = d.createBuffer({ size: n * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      enc.copyBufferToBuffer(src, 0, b, 0, n * 4);
      return b;
    };
    const rk = read(this.keys[0]);
    const rv = read(this.vals[0]);
    d.queue.submit([enc.finish()]);
    await Promise.all([rk.mapAsync(GPUMapMode.READ), rv.mapAsync(GPUMapMode.READ)]);
    const out: [Uint32Array, Uint32Array] = [
      new Uint32Array(rk.getMappedRange().slice(0)),
      new Uint32Array(rv.getMappedRange().slice(0)),
    ];
    rk.destroy();
    rv.destroy();
    return out;
  }

  idle(): Promise<void> {
    return this.device.queue.onSubmittedWorkDone();
  }

  /** Number of splats that survived culling last frame (async, for the stats readout). */
  async visibleCount(): Promise<number> {
    const read = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.info, 0, read, 0, 16);
    this.device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const n = new Uint32Array(read.getMappedRange())[0];
    read.unmap();
    read.destroy();
    return n;
  }

  destroy() {
    for (const b of [this.packed, this.chunks, this.semantic, this.codebook, this.splats,
      ...this.keys, ...this.vals, this.hist, this.sums, this.info, this.indirect, ...this.passParams]) {
      b?.destroy();
    }
  }
}
