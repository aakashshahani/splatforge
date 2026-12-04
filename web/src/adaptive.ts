// Keeps the frame rate smooth by trading render resolution for speed: splatting cost
// grows with pixel count, so on a slower GPU a 0.7x canvas is far better than a stutter.

export class AdaptiveResolution {
  scale: number;
  /** opacity below which splats are skipped; only raised once resolution is at its floor */
  cull = 0;
  private ema = 16.7;
  private since = 0;

  constructor(private min = 0.5, private max = 1, start = 1) {
    this.scale = start;
  }

  /** Feed the last frame's duration (seconds); adjusts scale at most twice a second. */
  update(dt: number) {
    const ms = Math.min(dt * 1000, 100);
    this.ema += (ms - this.ema) * 0.15;
    this.since += dt;
    if (this.since < 0.5) return;
    this.since = 0;
    if (this.ema > 24) {
      if (this.scale > this.min) this.scale = Math.max(this.min, this.scale - 0.1);
      // still slow at the lowest resolution: drop the faintest splats to shrink the sort
      else this.cull = Math.min(0.3, this.cull + 0.05);
    } else if (this.ema < 18) {
      // running at the display's refresh rate: restore detail first, then resolution
      if (this.cull > 0) this.cull = Math.max(0, this.cull - 0.025);
      else if (this.scale < this.max) this.scale = Math.min(this.max, this.scale + 0.05);
    }
  }

  /** Canvas pixel size for an element of the given CSS size. */
  size(cssW: number, cssH: number): [number, number] {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5) * this.scale;
    return [Math.max(1, Math.round(cssW * dpr)), Math.max(1, Math.round(cssH * dpr))];
  }
}
