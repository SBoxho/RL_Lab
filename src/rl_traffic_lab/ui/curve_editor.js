// Draw the traffic of an episode: one curve per road, from the start to the end.
//
// Drag across the picture to paint the curve of the chosen road. With the keyboard, Tab to a
// point, then use the arrow keys. A curve is a list of multiples of the base arrival rate.

const H = 240;
const PAD = { left: 40, right: 22, top: 12, bottom: 30 };

export default {
  template: `
    <div style="width:100%;user-select:none">
      <svg ref="svg" :viewBox="'0 0 ' + width + ' ${H}'" style="width:100%;display:block;cursor:crosshair;touch-action:none"
           role="group" :aria-label="'Cars per minute on the ' + names[active]"
           @pointerdown="start" @pointermove="move" @pointerup="stop" @pointercancel="stop">
        <g v-for="tick in ticks" :key="'y' + tick">
          <line :x1="x(0)" :x2="x(1)" :y1="y(tick / base)" :y2="y(tick / base)"
                style="stroke:var(--c303030)" />
          <text :x="${PAD.left - 6}" :y="y(tick / base) + 4" text-anchor="end" style="fill:var(--c9c9c9c);font-size:12px">{{ tick }}</text>
        </g>
        <text v-for="t in times" :key="'x' + t" :x="x(t)" :y="${H - 10}" text-anchor="middle"
              style="fill:var(--c9c9c9c);font-size:12px">{{ clock(t) }}</text>
        <g v-for="road in order" :key="road">
          <polygon v-if="road === active" :points="area(road)" :style="{fill: colors[road], opacity: 0.15}" />
          <polyline :points="line(road)" fill="none"
                    :style="{stroke: colors[road], strokeWidth: road === active ? 3 : 2, opacity: road === active ? 1 : 0.55}" />
        </g>
        <circle v-for="(v, i) in curves[active]" :key="i" :cx="x(i / (curves[active].length - 1))" :cy="y(v)"
                r="5" :style="{fill: colors[active], stroke: 'var(--c191919)', strokeWidth: 2}"
                tabindex="0" role="slider" :aria-valuenow="perMinute(v)" aria-valuemin="0"
                :aria-valuemax="perMinute(max)" :aria-valuetext="perMinute(v) + ' cars per minute'"
                :aria-label="clock(i / (curves[active].length - 1))" @keydown="key($event, i)" />
      </svg>
    </div>`,
  props: {
    values: Array, // one curve per road: [[...], [...]]
    names: Array, // of the roads
    colors: Array,
    active: Number, // the road being drawn
    base: Number, // cars per minute at the value 1
    max: Number,
    duration: Number, // seconds
  },
  emits: ["draw"],
  data() {
    return { curves: this.values.map((c) => [...c]), last: null, width: 600 };
  },
  mounted() {
    // As many units as pixels, so that the text has the same size on every screen.
    this.observer = new ResizeObserver(([entry]) => {
      if (entry.contentRect.width) this.width = Math.round(entry.contentRect.width);
    });
    this.observer.observe(this.$el);
  },
  unmounted() {
    this.observer.disconnect();
  },
  watch: {
    values(now) {
      if (!this.last) this.curves = now.map((c) => [...c]);
    },
  },
  computed: {
    // The road being drawn on top.
    order() {
      return this.curves.map((_, i) => i).sort((a, b) => (a === this.active) - (b === this.active));
    },
    ticks() {
      const top = this.max * this.base;
      const step = [1, 2, 5, 10, 20, 50].find((s) => top / s <= 6) || 100;
      return Array.from({ length: Math.floor(top / step) + 1 }, (_, i) => i * step);
    },
    times() {
      return [0, 0.25, 0.5, 0.75, 1];
    },
  },
  methods: {
    x(t) {
      return PAD.left + t * (this.width - PAD.left - PAD.right);
    },
    y(v) {
      return H - PAD.bottom - (v / this.max) * (H - PAD.top - PAD.bottom);
    },
    line(road) {
      const c = this.curves[road];
      return c.map((v, i) => `${this.x(i / (c.length - 1))},${this.y(v)}`).join(" ");
    },
    area(road) {
      return `${this.x(0)},${this.y(0)} ${this.line(road)} ${this.x(1)},${this.y(0)}`;
    },
    clock(t) {
      const s = Math.round(t * this.duration);
      return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
    },
    perMinute(v) {
      return Math.round(v * this.base * 10) / 10;
    },
    // Pointer position -> { i: nearest point, v: value }
    at(event) {
      const box = this.$refs.svg.getBoundingClientRect();
      const px = ((event.clientX - box.left) / box.width) * this.width;
      const py = ((event.clientY - box.top) / box.height) * H;
      const n = this.curves[this.active].length;
      const t = (px - PAD.left) / (this.width - PAD.left - PAD.right);
      const v = ((H - PAD.bottom - py) / (H - PAD.top - PAD.bottom)) * this.max;
      return { i: Math.min(n - 1, Math.max(0, Math.round(t * (n - 1)))), v: this.limit(v) };
    },
    limit(v) {
      return Math.round(Math.min(this.max, Math.max(0, v)) * 20) / 20;
    },
    start(event) {
      if (event.button) return;
      this.$refs.svg.setPointerCapture(event.pointerId);
      this.last = this.at(event);
      this.curves[this.active][this.last.i] = this.last.v;
    },
    move(event) {
      if (!this.last) return;
      const now = this.at(event);
      // A fast stroke skips points: put them on the line between the two positions.
      const steps = Math.abs(now.i - this.last.i);
      for (let k = 1; k <= steps; k++) {
        const i = this.last.i + Math.sign(now.i - this.last.i) * k;
        this.curves[this.active][i] = this.limit(this.last.v + ((now.v - this.last.v) * k) / steps);
      }
      if (!steps) this.curves[this.active][now.i] = now.v;
      this.last = now;
    },
    stop() {
      if (!this.last) return;
      this.last = null;
      this.send();
    },
    key(event, i) {
      const step = { ArrowUp: 0.1, ArrowRight: 0.1, ArrowDown: -0.1, ArrowLeft: -0.1 }[event.key];
      if (!step) return;
      event.preventDefault();
      this.curves[this.active][i] = this.limit(this.curves[this.active][i] + step);
      this.send();
    },
    send() {
      this.$emit("draw", { road: this.active, curve: [...this.curves[this.active]] });
    },
  },
};
