// Top-down intersection renderer.
//
// Python sends one compact frame per simulated step (see Intersection.snapshot()).
// This component only *interpolates* between consecutive frames with
// requestAnimationFrame. It never invents motion: every car position comes from the simulator.
//
// Linked junctions ("sites") are drawn side by side, each in its own square of `size` pixels.
// The frame then holds one frame per junction in `junctions`, and a car keeps its id when it
// drives on to the next one.

// The scene follows the page: night in the dark theme, day in the light one.
const NIGHT = {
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
  zebra: "#8a8a8a",
};
const DAY = {
  ...NIGHT,
  ground: "#eceee9",
  block: "#d9e5cf",
  road: "#666b72",
  box: "#5d6269",
  marking: "#b4b9bf",
  stopLine: "#ffffff",
  ink: "#191919",
  ink2: "#4d5550",
  moving: "#f4f7fa",
  waitLow: [255, 138, 61],
  waitHigh: [255, 92, 88],
  brake: "#ffd0c8",
  keep: "#257de0",
  switch: "#d95a17",
  lightOff: "#565b61",
  housing: "#23272b",
  zebra: "#e4e7ea",
};
let COLORS = NIGHT;

// For each arm: the heading of cars that drive in (dx, dy) and the side to their right (rx, ry).
// Traffic drives on the right, so cars from the North keep to the West half of their road.
const ARMS = {
  N: { dx: 0, dy: 1, rx: -1, ry: 0 },
  S: { dx: 0, dy: -1, rx: 1, ry: 0 },
  E: { dx: -1, dy: 0, rx: 0, ry: -1 },
  W: { dx: 1, dy: 0, rx: 0, ry: 1 },
};

export default {
  template: `
    <div style="position:relative;width:100%;" :style="{aspectRatio: siteNames().length + ' / 1'}">
      <canvas ref="canvas" style="width:100%;height:100%;display:block;border-radius:14px;"></canvas>
    </div>`,
  props: {
    // {approach, box, exit, vehicle_length, lanes: [{name, start, end, turn, slot}],
    //  crossings: [{name, arms}], sites: [name], links: [{lane, target_lane}]}
    geometry: Object,
    sight: String, // cars drawn normally: everything | halted | all_cars | nothing
  },
  mounted() {
    this.prev = new Map();
    this.next = new Map();
    this.leaving = [];
    this.prevWalkers = new Map();
    this.frame = null;
    this.t0 = performance.now();
    this.dur = 1000;
    this.simSeconds = 1;
    this.flashes = {};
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
    siteNames() {
      return (this.geometry && this.geometry.sites) || [""];
    },
    // The frame of every junction.
    parts(frame) {
      return frame.junctions || [frame];
    },
    fit() {
      const canvas = this.$refs.canvas;
      const rect = this.$el.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.round(rect.width * dpr));
      this.size = rect.width / this.siteNames().length; // side of the square of one junction
      canvas.height = Math.max(1, Math.round(this.size * dpr));
      this.dpr = dpr;
    },

    // ------------------------------------------------------------ data in
    pushFrame(frame, durationMs, simSeconds, events) {
      const now = performance.now();
      const current = new Map();
      for (const [id, car] of this.next) current.set(id, this.carAt(car, now));
      const next = new Map();
      this.parts(frame).forEach((part, site) => {
        for (const c of part.cars) {
          next.set(c[0], { id: c[0], site, lane: c[1], s: c[2], v: c[3], halted: c[4], wait: c[5] });
        }
      });
      this.leaving = [];
      for (const [id, car] of current) if (!next.has(id)) this.leaving.push(car);
      // Pedestrians: remember where each one is drawn now, to move on from there.
      const walkers = new Map();
      if (this.frame) {
        const a = this.alpha(now);
        this.parts(this.frame).forEach((part, site) => {
          for (const p of part.pedestrians || []) {
            const key = `${site}/${p[0]}`;
            const before = this.prevWalkers.get(key);
            walkers.set(key, before !== undefined && p[3] >= 0 ? before + (p[3] - before) * a : p[3]);
          }
        });
      }
      this.prevWalkers = walkers;
      this.prev = current;
      this.next = next;
      this.frame = frame;
      this.t0 = now;
      this.dur = Math.max(16, durationMs);
      this.simSeconds = simSeconds || 1;
      for (const event of events || []) this.flashes[event.site] = { ...event, at: now };
    },
    clear(frame) {
      this.prev = new Map();
      this.next = new Map();
      this.leaving = [];
      this.prevWalkers = new Map();
      this.frame = null;
      this.flashes = {};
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
      // A car that has just reached the next junction: the same place, seen from there.
      const g = this.geometry;
      const from = p.site === car.site ? p.s : p.s - (g.approach + g.box + g.exit);
      return { ...car, s: from + (car.s - from) * a, fade: 1 };
    },

    // ------------------------------------------------------------ geometry
    world() {
      const g = this.geometry || { approach: 100, box: 20, exit: 100, vehicle_length: 5, lanes: [] };
      const c = this.size / 2;
      // Lanes next to each other on each road (slot 0 is the one next to the centre line).
      const count = (arms) =>
        Math.max(1, ...g.lanes.filter((l) => arms.includes(l.start)).map((l) => l.slot + 1));
      const nNS = count("NS");
      const nEW = count("EW");
      // The physical road (20 m wide) would be a thin strip at this scale, so the box is
      // drawn wider and each segment (approach / box / exit) gets its own pixel scale.
      // The stop line therefore still sits exactly at the box edge.
      const k0 = this.size / (2 * g.approach + g.box);
      const width = Math.max((g.box / 2) * k0, (this.size * 0.17) / (1 + Math.max(nNS, nEW)));
      const halfX = width * nNS; // half width of the North-South road
      const halfY = width * nEW; // half width of the East-West road
      const kCar = (c - Math.max(halfX, halfY)) / g.approach; // px per metre for car lengths
      // Arms that exist. Without lanes (an empty geometry) all four are drawn.
      const used = new Set(g.lanes.flatMap((l) => [l.start, l.end]));
      const has = (name) => !used.size || used.has(name);
      return { g, c, width, lane: width / 2, halfX, halfY, nNS, nEW, kCar, has };
    },
    // One arm of the junction. `edge` is the distance from the centre to its stop line.
    arm(name, w) {
      const ns = name === "N" || name === "S";
      return { ...ARMS[name], ns, edge: ns ? w.halfY : w.halfX, slots: ns ? w.nNS : w.nEW };
    },
    // The lane of the outgoing road that cars from lane `l` use (0 = next to the centre line):
    // left turns take the inner one, right turns the outer one.
    exitSlot(l, w) {
      if (l.turn === "straight") return l.slot;
      return l.turn === "left" ? 0 : this.arm(l.end, w).slots - 1;
    },
    // Front-bumper position s (m) on a lane -> point + heading unit vector.
    place(l, s, w) {
      const { g, c } = w;
      const from = this.arm(l.start, w);
      if (s < 0 && g.links && g.links.length) {
        // On a link, still on the square of the junction before.
        const link = g.links.find((k) => g.lanes[k.target_lane] === l);
        if (link) {
          const p = this.place(g.lanes[link.lane], s + g.approach + g.box + g.exit, w);
          return { ...p, x: p.x - from.dx * this.size, y: p.y - from.dy * this.size };
        }
      }
      const to = this.arm(l.end, w);
      const side = w.lane + l.slot * w.width; // from the centre line of the road to the lane
      const boxEnd = g.approach + g.box;
      // Distance along the incoming road, measured from the edge of the picture.
      const straight = (d) => ({
        x: from.dx ? (from.dx > 0 ? d : this.size - d) : c + from.rx * side,
        y: from.dy ? (from.dy > 0 ? d : this.size - d) : c + from.ry * side,
        dx: from.dx,
        dy: from.dy,
      });
      const start = c - from.edge;
      if (s <= g.approach) return straight(s * (start / g.approach));
      const exitScale = (c - to.edge) / g.exit;
      if (l.turn === "straight") {
        if (s <= boxEnd) return straight(start + (s - g.approach) * ((2 * from.edge) / g.box));
        return straight(start + 2 * from.edge + (s - boxEnd) * exitScale);
      }
      // A turn: leave on the right half of the other road.
      const outSide = w.lane + this.exitSlot(l, w) * w.width;
      const p0 = straight(start);
      const p3 = {
        x: c - to.dx * to.edge - to.rx * outSide,
        y: c - to.dy * to.edge - to.ry * outSide,
      };
      if (s > boxEnd) {
        const d = (s - boxEnd) * exitScale;
        return { x: p3.x - to.dx * d, y: p3.y - to.dy * d, dx: -to.dx, dy: -to.dy };
      }
      return this.onCurve(p0, p3, from, to, (s - g.approach) / g.box);
    },
    // Point at the given fraction of the length of the curve through the box. It stays flat
    // enough for two opposite left turns to pass each other.
    onCurve(p0, p3, from, to, fraction) {
      const along = Math.abs((p3.x - p0.x) * from.dx + (p3.y - p0.y) * from.dy) / 3;
      const across = Math.abs((p3.x - p0.x) * to.dx + (p3.y - p0.y) * to.dy) * 0.4;
      const p1 = { x: p0.x + from.dx * along, y: p0.y + from.dy * along };
      const p2 = { x: p3.x + to.dx * across, y: p3.y + to.dy * across };
      const at = (t) => {
        const u = 1 - t;
        const mix = (k) =>
          u * u * u * p0[k] + 3 * u * u * t * p1[k] + 3 * u * t * t * p2[k] + t * t * t * p3[k];
        return { x: mix("x"), y: mix("y") };
      };
      const n = 24;
      const points = Array.from({ length: n + 1 }, (_, i) => at(i / n));
      const lengths = [];
      for (let i = 0; i < n; i++) {
        lengths.push(Math.hypot(points[i + 1].x - points[i].x, points[i + 1].y - points[i].y));
      }
      let rest = fraction * lengths.reduce((a, b) => a + b, 0);
      let i = 0;
      while (i < n - 1 && rest > lengths[i]) rest -= lengths[i++];
      const dx = (points[i + 1].x - points[i].x) / lengths[i];
      const dy = (points[i + 1].y - points[i].y) / lengths[i];
      return { x: points[i].x + dx * rest, y: points[i].y + dy * rest, dx, dy };
    },

    // ------------------------------------------------------------ drawing
    // Run `paint` with the origin at the top left corner of a junction's square.
    atSite(ctx, site, paint) {
      if (!site) return paint();
      ctx.save();
      ctx.translate(site * this.size, 0);
      paint();
      ctx.restore();
    },
    draw(now) {
      const canvas = this.$refs.canvas;
      if (!canvas || !this.size) return;
      COLORS = document.body.classList.contains("body--light") ? DAY : NIGHT;
      const ctx = canvas.getContext("2d");
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      const w = this.world();
      this.siteNames().forEach((_, k) => this.atSite(ctx, k, () => this.drawGround(ctx, w)));
      if (!this.frame) return;
      const parts = this.parts(this.frame);
      const each = (paint) => parts.forEach((f, k) => this.atSite(ctx, k, () => paint(f, k)));
      each((f) => this.drawLights(ctx, w, f));
      const paintCar = (car) => this.atSite(ctx, car.site, () => this.drawCar(ctx, w, car));
      const a = this.alpha(now);
      for (const car of this.leaving) {
        const s = car.s + Math.max(car.v, 6) * this.simSeconds * a;
        paintCar({ ...car, s, fade: 1 - a });
      }
      for (const car of this.next.values()) paintCar(this.carAt(car, now));
      each((f, k) => this.drawPedestrians(ctx, w, now, f, k));
      each((f, k) => this.drawLabels(ctx, w, f, k));
      each((_, k) => this.drawFlash(ctx, w, now, this.flashes[k]));
    },

    drawGround(ctx, w) {
      const { c, halfX, halfY } = w;
      const S = this.size;
      ctx.fillStyle = COLORS.ground;
      ctx.fillRect(0, 0, S, S);
      // City blocks (rounded corners give a softer, map-like look)
      ctx.fillStyle = COLORS.block;
      const r = 18;
      const corners = {
        NW: [0, 0, c - halfX, c - halfY],
        NE: [c + halfX, 0, S - c - halfX, c - halfY],
        SW: [0, c + halfY, c - halfX, S - c - halfY],
        SE: [c + halfX, c + halfY, S - c - halfX, S - c - halfY],
      };
      // Where an arm is missing, one long block replaces the two corners beside it.
      const sides = {
        N: [0, 0, S, c - halfY],
        S: [0, c + halfY, S, S - c - halfY],
        W: [0, 0, c - halfX, S],
        E: [c + halfX, 0, S - c - halfX, S],
      };
      const missing = Object.keys(sides).filter((name) => !w.has(name));
      const blocks = [
        ...Object.keys(corners).filter((k) => !missing.some((m) => k.includes(m))).map((k) => corners[k]),
        ...missing.map((name) => sides[name]),
      ];
      for (const [x, y, bw, bh] of blocks) {
        ctx.beginPath();
        ctx.roundRect(x + 6, y + 6, bw - 12, bh - 12, r);
        ctx.fill();
      }
      // Roads
      ctx.fillStyle = COLORS.road;
      const [top, bottom] = [w.has("N") ? 0 : c, w.has("S") ? S : c];
      const [left, right] = [w.has("W") ? 0 : c, w.has("E") ? S : c];
      ctx.fillRect(c - halfX, top, 2 * halfX, bottom - top);
      ctx.fillRect(left, c - halfY, right - left, 2 * halfY);
      ctx.fillStyle = COLORS.box;
      ctx.fillRect(c - halfX, c - halfY, 2 * halfX, 2 * halfY);
      for (const crossing of this.crossings(w)) this.drawZebra(ctx, w, crossing);
      // Centre lines (dashed) outside the box
      ctx.strokeStyle = COLORS.marking;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([10, 10]);
      ctx.beginPath();
      const centreLines = {
        N: [c, 0, c, c - halfY], S: [c, c + halfY, c, S],
        W: [0, c, c - halfX, c], E: [c + halfX, c, S, c],
      };
      for (const [name, [x0, y0, x1, y1]] of Object.entries(centreLines)) {
        if (!w.has(name)) continue;
        ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      for (const name of "NSEW") {
        if (w.has(name) && this.arm(name, w).slots > 1) this.drawWideArm(ctx, w, name);
      }
      // Stop line of every lane, from its left to its right end
      ctx.strokeStyle = COLORS.stopLine;
      ctx.lineWidth = 3;
      ctx.beginPath();
      for (const l of w.g.lanes) {
        const a = this.arm(l.start, w);
        const p = this.onArm(a, w, a.edge, l.slot * w.width);
        const q = this.onArm(a, w, a.edge, (l.slot + 1) * w.width);
        ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y);
      }
      ctx.stroke();
    },
    // Crossings, each with the road it crosses: "NS" (walk from West to East) or "EW".
    crossings(w) {
      return (w.g.crossings || []).map((x, k) => ({
        ...x,
        k,
        road: x.arms.some((a) => a === "N" || a === "S") ? "NS" : "EW",
      }));
    },
    // A point on a crossing: `along` from 0 (start kerb of side 0) to 1, `across` in -1..1.
    onCrossing(w, crossing, along, across) {
      const { c, halfX, halfY } = w;
      if (crossing.road === "NS") {
        return { x: c - halfX + 2 * halfX * along, y: c + across * halfY * 0.62 };
      }
      return { x: c + across * halfX * 0.62, y: c - halfY + 2 * halfY * along };
    },
    drawZebra(ctx, w, crossing) {
      const { c, halfX, halfY } = w;
      ctx.fillStyle = COLORS.zebra;
      const ns = crossing.road === "NS";
      const span = ns ? 2 * halfX : 2 * halfY; // across the road
      const depth = (ns ? 2 * halfY : 2 * halfX) * 0.75; // along the road
      const n = Math.max(4, Math.round(span / 9));
      const bar = span / (2 * n - 1);
      for (let i = 0; i < n; i++) {
        const offset = i * 2 * bar;
        if (ns) ctx.fillRect(c - halfX + offset, c - depth / 2, bar, depth);
        else ctx.fillRect(c - depth / 2, c - halfY + offset, depth, bar);
      }
    },
    // Waiting pedestrians stand on the kerb, in rows; walking ones cross the zebra.
    drawPedestrians(ctx, w, now, f, site) {
      if (!f.pedestrians || !f.pedestrians.length) return;
      const r = Math.max(3, this.size / 115);
      const a = this.alpha(now);
      const slot = {}; // waiting pedestrians drawn so far, per crossing and side
      for (const [id, k, side, progress, wait] of f.pedestrians) {
        const crossing = this.crossings(w)[k];
        let p;
        if (progress < 0) {
          const key = `${k}/${side}`;
          const j = (slot[key] = (slot[key] ?? -1) + 1);
          const col = j % 3;
          const row = Math.floor(j / 3);
          const kerb = this.onCrossing(w, crossing, side, 0);
          const out = (side ? 1 : -1) * (r * 2.6 + col * r * 2.5);
          const down = (row - 1) * r * 2.5;
          p = crossing.road === "NS"
            ? { x: kerb.x + out, y: kerb.y + down }
            : { x: kerb.x + down, y: kerb.y + out };
        } else {
          const before = this.prevWalkers.get(`${site}/${id}`);
          const shown = before === undefined ? progress : before + (progress - before) * a;
          const along = side ? 1 - shown : shown;
          p = this.onCrossing(w, crossing, along, ((id * 7) % 9) / 4 - 1);
        }
        ctx.fillStyle = progress < 0 ? this.carColor({ halted: 1, wait }) : COLORS.moving;
        ctx.beginPath();
        ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
        ctx.fill();
      }
    },
    // Point on an arm: `out` px from the centre of the junction, `side` px to the right of the
    // centre line as seen by a driver coming in (negative = the outgoing half).
    onArm(a, w, out, side) {
      return { x: w.c - a.dx * out + a.rx * side, y: w.c - a.dy * out + a.ry * side };
    },
    // Does an island fill the inner part of the outgoing half? It does if no car leaves there.
    hasIsland(name, w) {
      if (this.arm(name, w).slots < 2) return false;
      return !w.g.lanes.some((l) => l.end === name && this.exitSlot(l, w) === 0);
    },
    // Several incoming lanes: a line between them and painted arrows. The outgoing half has
    // either as many lanes or an island.
    drawWideArm(ctx, w, name) {
      const a = this.arm(name, w);
      const far = w.c;
      ctx.strokeStyle = COLORS.marking;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let i = 1; i < a.slots; i++) {
        const p = this.onArm(a, w, a.edge, i * w.width);
        const q = this.onArm(a, w, far, i * w.width);
        ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y);
      }
      if (this.hasIsland(name, w)) {
        const inner = (a.slots - 1) * w.width;
        const corner = this.onArm(a, w, a.edge, -inner);
        const end = this.onArm(a, w, far, -inner);
        const mid = this.onArm(a, w, a.edge, 0);
        ctx.moveTo(mid.x, mid.y); ctx.lineTo(corner.x, corner.y); ctx.lineTo(end.x, end.y);
        for (let d = a.edge; d < far; d += 14) {
          const p = this.onArm(a, w, d, 0);
          const q = this.onArm(a, w, d + inner * 0.6, -inner);
          ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y);
        }
      } else {
        for (let i = 1; i < a.slots; i++) {
          const p = this.onArm(a, w, a.edge, -i * w.width);
          const q = this.onArm(a, w, far, -i * w.width);
          ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y);
        }
      }
      ctx.stroke();
      for (const l of w.g.lanes) {
        if (l.start !== name) continue;
        const p = this.onArm(a, w, a.edge + w.width * 1.1, w.lane + l.slot * w.width);
        this.drawTurnArrow(ctx, p, a, l.turn, w.width * 0.8, COLORS.marking);
      }
    },
    // An arrow for drivers that come in on arm `a`, pointing where the lane goes.
    drawTurnArrow(ctx, p, a, turn, length, color) {
      const h = length / 2;
      ctx.save();
      ctx.translate(p.x, p.y);
      ctx.rotate(Math.atan2(a.dy, a.dx)); // x = ahead, y = to the right
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(1.5, length / 9);
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      const tip = length * 0.22;
      ctx.beginPath();
      ctx.moveTo(-h, 0);
      if (turn === "straight") {
        ctx.lineTo(h, 0);
        ctx.moveTo(h - tip, -tip); ctx.lineTo(h, 0); ctx.lineTo(h - tip, tip);
      } else {
        const y = turn === "left" ? -1 : 1;
        const bend = h * 0.3;
        ctx.lineTo(bend, 0); ctx.lineTo(bend, y * h * 0.8);
        ctx.moveTo(bend - tip, y * (h * 0.8 - tip));
        ctx.lineTo(bend, y * h * 0.8);
        ctx.lineTo(bend + tip, y * (h * 0.8 - tip));
      }
      ctx.stroke();
      ctx.restore();
    },

    drawLights(ctx, w, f) {
      const { c, halfX, halfY } = w;
      const S = this.size;
      const r = Math.max(4, this.size / 110);
      const gap = r * 2.4;
      // Signal heads sit on the curb to the driver's right, just before the stop line.
      const heads = {
        N: { x: c - halfX - gap * 1.3, y: c - halfY - gap * 3.4, vertical: true },
        S: { x: c + halfX + gap * 1.3, y: S - (c - halfY) + gap * 1.0, vertical: true },
        E: { x: S - (c - halfX) + gap * 1.0, y: c - halfY - gap * 1.3, vertical: false },
        W: { x: c - halfX - gap * 3.4, y: c + halfY + gap * 1.3, vertical: false },
      };
      this.drawWalkLights(ctx, w, f);
      w.g.lanes.forEach((l, i) => {
        const a = this.arm(l.start, w);
        const h = { ...heads[l.start] };
        // A turn lane has its own head with arrows: on the island to the driver's left, or
        // without an island next to the other heads on the curb, in the order of the lanes.
        const arrow = l.turn !== "straight" && a.slots > 1;
        if (a.slots > 1 && !this.hasIsland(l.start, w)) {
          h.x += a.rx * l.slot * gap * 1.6;
          h.y += a.ry * l.slot * gap * 1.6;
        } else if (arrow) {
          if (a.ns) h.x = c - a.rx * w.lane;
          else h.y = c - a.ry * w.lane;
        }
        const state = f.lights[i];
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
          const color = on ? COLORS.lightOn[name] : COLORS.lightOff;
          if (arrow) {
            const exit = ARMS[l.end];
            this.drawTurnArrow(ctx, { x, y }, { dx: -exit.dx, dy: -exit.dy }, "straight", r * 1.9, color);
          } else {
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(x, y, r, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.shadowBlur = 0;
        });
      });
    },

    // Two square lamps per kerb: red = wait, green = walk. Red blinks while the walk light is
    // yellow (do not start to cross).
    drawWalkLights(ctx, w, f) {
      const r = Math.max(4, this.size / 110);
      const gap = r * 2.4;
      const blink = Math.floor(performance.now() / 400) % 2 === 0;
      for (const crossing of this.crossings(w)) {
        const state = f.walk ? f.walk[crossing.k] : "R";
        for (const side of [0, 1]) {
          // Beside the zebra, on the kerb: below it on side 0, above it on side 1.
          const kerb = this.onCrossing(w, crossing, side, side ? -1 : 1);
          const lamp = gap * 0.85;
          const hw = lamp * 1.35;
          const hh = lamp * 2.5;
          const ns = crossing.road === "NS";
          const x = ns ? (side ? kerb.x + gap * 0.7 : kerb.x - gap * 0.7 - hw) : kerb.x - hw / 2;
          const y = ns ? (side ? kerb.y - hh - gap * 0.4 : kerb.y + gap * 0.4) : kerb.y - hh / 2;
          ctx.fillStyle = COLORS.housing;
          ctx.beginPath();
          ctx.roundRect(x, y, hw, hh, r / 2);
          ctx.fill();
          const lamps = [
            ["R", state === "R" || (state === "Y" && blink)],
            ["G", state === "G"],
          ];
          lamps.forEach(([color, on], i) => {
            ctx.fillStyle = on ? COLORS.lightOn[color] : COLORS.lightOff;
            if (on) {
              ctx.shadowColor = COLORS.lightOn[color];
              ctx.shadowBlur = r * 2;
            }
            ctx.fillRect(x + (hw - lamp) / 2, y + lamp * 0.2 + i * lamp * 1.1, lamp, lamp);
            ctx.shadowBlur = 0;
          });
        }
      }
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
      if (this.sight === "nothing" || car.s > g.approach || (car.s < 0 && !car.halted)) return false;
      return this.sight === "all_cars" || !!car.halted;
    },

    drawCar(ctx, w, car) {
      const { kCar, g, lane } = w;
      const p = this.place(g.lanes[car.lane], car.s, w);
      const len = g.vehicle_length * kCar * 1.25; // slightly exaggerated for legibility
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

    drawLabels(ctx, w, f, site) {
      const { c, halfX, halfY } = w;
      const S = this.size;
      const font = Math.max(11, S / 52);
      ctx.font = `600 ${font}px system-ui, -apple-system, "Segoe UI", sans-serif`;
      ctx.textBaseline = "middle";
      const pad = font * 0.9;
      const short = S < 240; // two junctions on a phone: shorter labels, clear of the lights
      const side = pad * 1.2 + (short ? font * 1.4 : 0);
      const spots = {
        N: { x: c - halfX - pad, y: pad * 1.4, align: "right", next: 1 },
        S: { x: c + halfX + pad, y: S - pad * 1.4, align: "left", next: -1 },
        E: { x: S - pad, y: c - halfY - side, align: "right", next: -1 },
        W: { x: pad, y: c + halfY + side, align: "left", next: 1 },
      };
      const lines = {}; // labels already written for each arm
      w.g.lanes.forEach(({ name, start }, a) => {
        const p = spots[start];
        const line = (lines[start] = (lines[start] ?? -1) + 1);
        const q = f.queues[a];
        const back = f.backlog[a];
        const text = short
          ? `${name} ${q}` + (back ? ` +${back}` : "")
          : `${name}  ${q} queued` + (back ? `  (+${back} at entry)` : "");
        ctx.textAlign = p.align;
        ctx.fillStyle = q > 0 ? COLORS.ink : COLORS.ink2;
        ctx.fillText(text, p.x, p.y + p.next * line * font * 1.5);
      });
      for (const crossing of this.crossings(w)) {
        const q = f.waiting ? f.waiting[crossing.k] : 0;
        ctx.textAlign = "left";
        ctx.fillStyle = q > 0 ? COLORS.ink : COLORS.ink2;
        ctx.fillText(`${crossing.name}  ${q} waiting`, pad, c + (crossing.k + 2) * font * 1.5);
      }
      ctx.textAlign = "left";
      const name = this.siteNames()[site];
      if (name) {
        ctx.fillStyle = COLORS.ink;
        // One line below the queue of the north arm, which can be a long text.
        ctx.fillText(short ? name : `${name} light`, pad, pad * 1.4 + font * 1.5);
      }
      if (site) return;
      // Clock: bottom left, the only corner without a queue label next to it
      ctx.fillStyle = COLORS.ink2;
      ctx.font = `500 ${font}px system-ui, -apple-system, "Segoe UI", sans-serif`;
      ctx.fillText(`t = ${f.t} s`, pad, S - pad * 1.4);
    },

    drawFlash(ctx, w, now, flash) {
      if (!flash) return;
      const age = (now - flash.at) / 1000;
      const life = Math.max(0.8, Math.min(2.0, flash.hold || 1.2));
      if (age > life) return;
      const { c } = w;
      const a = age < life * 0.7 ? 1 : 1 - (age - life * 0.7) / (life * 0.3);
      const isSwitch = flash.action === "SWITCH";
      const font = Math.max(12, this.size / 40);
      const label = flash.action + (flash.explored ? " · explore" : "");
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
