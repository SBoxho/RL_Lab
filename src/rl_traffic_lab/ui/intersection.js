// Top-down intersection renderer.
//
// Python sends one compact frame per simulated step (see Intersection.snapshot()).
// This component only *interpolates* between consecutive frames with
// requestAnimationFrame. It never invents motion: every car position comes from the simulator.

const COLORS = {
  page: "#0b0b0b",
  ground: "#131313",
  block: "#171717",
  road: "#262626",
  box: "#2c2c2c",
  marking: "#5a5a5a",
  stopLine: "#d9d9d9",
  ink: "#efefef",
  ink2: "#9c9c9c",
  moving: "#cfd8e3",
  waitLow: [231, 102, 36], // #e76624
  waitHigh: [235, 98, 99], // #eb6263
  brake: "#ff3b3b",
  keep: "#338ced",
  switch: "#e76624",
  lightOn: { G: "#0aac23", Y: "#fbb315", R: "#dc3c3d" },
  lightOff: "#2a2a2a",
  housing: "#0e0e0e",
};

export default {
  template: `
    <div style="position:relative;width:100%;aspect-ratio:1/1;">
      <canvas ref="canvas" style="width:100%;height:100%;display:block;border-radius:14px;"></canvas>
    </div>`,
  props: {
    geometry: Object, // {approach, box, exit, vehicle_length, lanes: [{name, start}, ...]}
    sight: String, // cars drawn normally: everything | halted | all_cars | nothing
  },
  mounted() {
    this.prev = new Map();
    this.next = new Map();
    this.leaving = [];
    this.frame = null;
    this.t0 = performance.now();
    this.dur = 1000;
    this.simSeconds = 1;
    this.flash = null;
    this.resizeObserver = new ResizeObserver(() => this.fit());
    this.resizeObserver.observe(this.$el);
    this.fit();
    const loop = (now) => {
      this.draw(now);
      this.raf = requestAnimationFrame(loop);
    };
    this.raf = requestAnimationFrame(loop);
  },
  unmounted() {
    cancelAnimationFrame(this.raf);
    this.resizeObserver.disconnect();
  },
  methods: {
    fit() {
      const canvas = this.$refs.canvas;
      const rect = this.$el.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.round(rect.width * dpr));
      canvas.height = Math.max(1, Math.round(rect.width * dpr));
      this.size = rect.width;
      this.dpr = dpr;
    },

    // ------------------------------------------------------------ data in
    pushFrame(frame, durationMs, simSeconds, event) {
      const now = performance.now();
      const current = new Map();
      for (const [id, car] of this.next) current.set(id, this.carAt(car, now));
      const next = new Map();
      for (const c of frame.cars) {
        next.set(c[0], { id: c[0], lane: c[1], s: c[2], v: c[3], halted: c[4], wait: c[5] });
      }
      this.leaving = [];
      for (const [id, car] of current) if (!next.has(id)) this.leaving.push(car);
      this.prev = current;
      this.next = next;
      this.frame = frame;
      this.t0 = now;
      this.dur = Math.max(16, durationMs);
      this.simSeconds = simSeconds || 1;
      if (event) this.flash = { ...event, at: now };
    },
    clear(frame) {
      this.prev = new Map();
      this.next = new Map();
      this.leaving = [];
      this.flash = null;
      this.pushFrame(frame, 1, 1, null);
    },

    // ------------------------------------------------------------ interpolation
    alpha(now) {
      const x = Math.min(1, Math.max(0, (now - this.t0) / this.dur));
      return x;
    },
    carAt(car, now) {
      const p = this.prev.get(car.id);
      if (!p) return { ...car, fade: Math.min(1, this.alpha(now) * 3) };
      const a = this.alpha(now);
      return { ...car, s: p.s + (car.s - p.s) * a, fade: 1 };
    },

    // ------------------------------------------------------------ geometry
    world() {
      const g = this.geometry || { approach: 100, box: 20, exit: 100, vehicle_length: 5, lanes: [] };
      const c = this.size / 2;
      // The physical road (20 m wide) would be a thin strip at this scale, so the box is
      // drawn wider and each segment (approach / box / exit) gets its own pixel scale.
      // The stop line therefore still sits exactly at the box edge.
      const k0 = this.size / (2 * g.approach + g.box);
      const half = Math.max((g.box / 2) * k0, this.size * 0.085);
      const approachPx = c - half;
      const kA = approachPx / g.approach; // px per metre on the approach
      const kB = (2 * half) / g.box; // px per metre inside the box
      const kX = (this.size - c - half) / g.exit; // px per metre on the exit
      const lane = half / 2; // lane centre offset from the road centre line
      return { g, c, half, lane, approachPx, kA, kB, kX };
    },
    dist(s, w) {
      const { g, approachPx, half, kA, kB, kX } = w;
      if (s <= g.approach) return s * kA;
      if (s <= g.approach + g.box) return approachPx + (s - g.approach) * kB;
      return approachPx + 2 * half + (s - g.approach - g.box) * kX;
    },
    // Front-bumper position s (m) on a lane from arm `start` -> point + heading unit vector.
    place(start, s, w) {
      const { c, lane } = w;
      const d = this.dist(s, w);
      switch (start) {
        case "N": return { x: c - lane, y: d, dx: 0, dy: 1 }; // heading south
        case "S": return { x: c + lane, y: this.size - d, dx: 0, dy: -1 };
        case "E": return { x: this.size - d, y: c - lane, dx: -1, dy: 0 };
        default: return { x: d, y: c + lane, dx: 1, dy: 0 }; // "W"
      }
    },

    // ------------------------------------------------------------ drawing
    draw(now) {
      const canvas = this.$refs.canvas;
      if (!canvas || !this.size) return;
      const ctx = canvas.getContext("2d");
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      const w = this.world();
      this.drawGround(ctx, w);
      if (!this.frame) return;
      this.drawLights(ctx, w);
      const a = this.alpha(now);
      for (const car of this.leaving) {
        const s = car.s + Math.max(car.v, 6) * this.simSeconds * a;
        this.drawCar(ctx, w, { ...car, s, fade: 1 - a });
      }
      for (const car of this.next.values()) this.drawCar(ctx, w, this.carAt(car, now));
      this.drawLabels(ctx, w);
      this.drawFlash(ctx, w, now);
    },

    drawGround(ctx, w) {
      const { c, half, approachPx } = w;
      const S = this.size;
      ctx.fillStyle = COLORS.ground;
      ctx.fillRect(0, 0, S, S);
      // City blocks (rounded corners give a softer, map-like look)
      ctx.fillStyle = COLORS.block;
      const r = 18;
      const blocks = [
        [0, 0, c - half, c - half], [c + half, 0, S - c - half, c - half],
        [0, c + half, c - half, S - c - half], [c + half, c + half, S - c - half, S - c - half],
      ];
      for (const [x, y, bw, bh] of blocks) {
        ctx.beginPath();
        ctx.roundRect(x + 6, y + 6, bw - 12, bh - 12, r);
        ctx.fill();
      }
      // Roads
      ctx.fillStyle = COLORS.road;
      ctx.fillRect(c - half, 0, 2 * half, S);
      ctx.fillRect(0, c - half, S, 2 * half);
      ctx.fillStyle = COLORS.box;
      ctx.fillRect(c - half, c - half, 2 * half, 2 * half);
      // Centre lines (dashed) outside the box
      ctx.strokeStyle = COLORS.marking;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([10, 10]);
      ctx.beginPath();
      ctx.moveTo(c, 0); ctx.lineTo(c, c - half);
      ctx.moveTo(c, c + half); ctx.lineTo(c, S);
      ctx.moveTo(0, c); ctx.lineTo(c - half, c);
      ctx.moveTo(c + half, c); ctx.lineTo(S, c);
      ctx.stroke();
      ctx.setLineDash([]);
      // Stop line of every lane, from its left to its right end
      ctx.strokeStyle = COLORS.stopLine;
      ctx.lineWidth = 3;
      const stop = approachPx;
      const lines = {
        N: [c - half, stop, c, stop],
        S: [c, S - stop, c + half, S - stop],
        E: [S - stop, c - half, S - stop, c],
        W: [stop, c, stop, c + half],
      };
      ctx.beginPath();
      for (const { start } of w.g.lanes) {
        const [x0, y0, x1, y1] = lines[start];
        ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
      }
      ctx.stroke();
    },

    drawLights(ctx, w) {
      const { c, half, approachPx } = w;
      const S = this.size;
      const stop = approachPx;
      const r = Math.max(4, this.size / 110);
      const gap = r * 2.4;
      // Signal heads sit on the curb to the driver's right, just before the stop line.
      const heads = {
        N: { x: c - half - gap * 1.3, y: stop - gap * 3.4, vertical: true },
        S: { x: c + half + gap * 1.3, y: S - stop + gap * 1.0, vertical: true },
        E: { x: S - stop + gap * 1.0, y: c - half - gap * 1.3, vertical: false },
        W: { x: stop - gap * 3.4, y: c + half + gap * 1.3, vertical: false },
      };
      w.g.lanes.forEach(({ start }, a) => {
        const h = heads[start];
        const state = this.frame.lights[a];
        const order = ["R", "Y", "G"];
        const bw = h.vertical ? gap * 1.2 : gap * 3.3;
        const bh = h.vertical ? gap * 3.3 : gap * 1.2;
        ctx.fillStyle = COLORS.housing;
        ctx.beginPath();
        ctx.roundRect(h.x - gap * 0.6, h.y - gap * 0.6, bw, bh, r);
        ctx.fill();
        order.forEach((name, i) => {
          const x = h.vertical ? h.x : h.x + i * gap;
          const y = h.vertical ? h.y + i * gap : h.y;
          const on = state === name;
          if (on) {
            ctx.shadowColor = COLORS.lightOn[name];
            ctx.shadowBlur = r * 2.5;
          }
          ctx.fillStyle = on ? COLORS.lightOn[name] : COLORS.lightOff;
          ctx.beginPath();
          ctx.arc(x, y, r, 0, Math.PI * 2);
          ctx.fill();
          ctx.shadowBlur = 0;
        });
      });
    },

    carColor(car) {
      if (!car.halted) return COLORS.moving;
      const t = Math.min(1, car.wait / 60);
      const [r0, g0, b0] = COLORS.waitLow;
      const [r1, g1, b1] = COLORS.waitHigh;
      const mix = (u, v) => Math.round(u + (v - u) * t);
      return `rgb(${mix(r0, r1)},${mix(g0, g1)},${mix(b0, b1)})`;
    },

    // Can the controller count this car? Mirrors Intersection.queues() and on_road().
    isSeen(car, g) {
      if (!this.sight || this.sight === "everything") return true;
      if (this.sight === "nothing" || car.s > g.approach) return false;
      return this.sight === "all_cars" || !!car.halted;
    },

    drawCar(ctx, w, car) {
      const { kA, g, lane } = w;
      const p = this.place(g.lanes[car.lane].start, car.s, w);
      const len = g.vehicle_length * kA * 1.25; // slightly exaggerated for legibility
      const wid = Math.min(lane * 1.1, len * 0.58);
      const fade = car.s > g.approach + g.box + g.exit - 12
        ? Math.max(0, (g.approach + g.box + g.exit - car.s) / 12) : 1;
      ctx.save();
      ctx.globalAlpha = Math.max(0, Math.min(1, (car.fade ?? 1) * fade)) * (this.isSeen(car, g) ? 1 : 0.22);
      ctx.translate(p.x, p.y);
      ctx.rotate(Math.atan2(p.dy, p.dx));
      // body: from rear (-len) to front (0) along the heading
      ctx.fillStyle = this.carColor(car);
      ctx.beginPath();
      ctx.roundRect(-len, -wid / 2, len, wid, Math.min(4, wid / 3));
      ctx.fill();
      // windscreen
      ctx.fillStyle = "rgba(11,11,11,0.55)";
      ctx.fillRect(-len * 0.42, -wid * 0.34, len * 0.16, wid * 0.68);
      if (car.halted) {
        ctx.fillStyle = COLORS.brake;
        ctx.shadowColor = COLORS.brake;
        ctx.shadowBlur = 6;
        ctx.fillRect(-len, -wid / 2 + 1, 2, wid * 0.28);
        ctx.fillRect(-len, wid / 2 - 1 - wid * 0.28, 2, wid * 0.28);
        ctx.shadowBlur = 0;
      }
      ctx.restore();
    },

    drawLabels(ctx, w) {
      const { c, half } = w;
      const S = this.size;
      const f = this.frame;
      const font = Math.max(11, S / 52);
      ctx.font = `600 ${font}px system-ui, -apple-system, "Segoe UI", sans-serif`;
      ctx.textBaseline = "middle";
      const pad = font * 0.9;
      const spots = {
        N: { x: c - half - pad, y: pad * 1.4, align: "right" },
        S: { x: c + half + pad, y: S - pad * 1.4, align: "left" },
        E: { x: S - pad, y: c - half - pad * 1.2, align: "right" },
        W: { x: pad, y: c + half + pad * 1.2, align: "left" },
      };
      w.g.lanes.forEach(({ name, start }, a) => {
        const p = spots[start];
        const q = f.queues[a];
        const back = f.backlog[a];
        const text = `${name}  ${q} queued` + (back ? `  (+${back} at entry)` : "");
        ctx.textAlign = p.align;
        ctx.fillStyle = q > 0 ? COLORS.ink : COLORS.ink2;
        ctx.fillText(text, p.x, p.y);
      });
      // Clock: bottom left, the only corner without a queue label next to it
      ctx.textAlign = "left";
      ctx.fillStyle = COLORS.ink2;
      ctx.font = `500 ${font}px system-ui, -apple-system, "Segoe UI", sans-serif`;
      ctx.fillText(`t = ${f.t} s`, pad, S - pad * 1.4);
    },

    drawFlash(ctx, w, now) {
      if (!this.flash) return;
      const age = (now - this.flash.at) / 1000;
      const life = Math.max(0.8, Math.min(2.0, this.flash.hold || 1.2));
      if (age > life) return;
      const { c } = w;
      const a = age < life * 0.7 ? 1 : 1 - (age - life * 0.7) / (life * 0.3);
      const isSwitch = this.flash.action === "SWITCH";
      const font = Math.max(12, this.size / 40);
      const label = this.flash.action + (this.flash.explored ? " · explore" : "");
      ctx.save();
      ctx.globalAlpha = a;
      ctx.font = `700 ${font}px system-ui, -apple-system, "Segoe UI", sans-serif`;
      const tw = ctx.measureText(label).width;
      const bw = tw + font * 1.4;
      const bh = font * 1.9;
      ctx.fillStyle = isSwitch ? COLORS.switch : COLORS.keep;
      ctx.beginPath();
      ctx.roundRect(c - bw / 2, c - bh / 2, bw, bh, bh / 2);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, c, c + 1);
      ctx.restore();
    },
  },
};
