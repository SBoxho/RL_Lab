// The guided tour: a frame around the element marked data-tour="<target>" and a card next to it.
//
// The page below stays usable. Tabs are opened by Python, so the element may appear a little
// later than the new target: until then the card waits at the bottom of the window.

const GAP = 12;
const SETTLE = 600; // ms after a step during which the page may still grow

export default {
  template: `
    <div v-show="target" style="position:absolute">
      <div v-show="found" ref="ring" class="lab-tour-ring" aria-hidden="true"></div>
      <div ref="card" class="lab-card lab-tour" role="dialog" aria-label="Guided tour">
        <slot></slot>
      </div>
    </div>`,
  props: {
    target: String, // empty = no tour
  },
  emits: ["leave"],
  data() {
    return { found: false };
  },
  mounted() {
    window.addEventListener("keydown", this.key, true);
    if (this.target) this.start();
  },
  unmounted() {
    window.removeEventListener("keydown", this.key, true);
    cancelAnimationFrame(this.frame);
  },
  watch: {
    target(now) {
      if (now) this.start();
      else this.stop();
    },
  },
  methods: {
    start() {
      cancelAnimationFrame(this.frame);
      this.found = false;
      this.since = null; // when the element was found
      this.frame = requestAnimationFrame(this.follow);
    },
    stop() {
      cancelAnimationFrame(this.frame);
      this.element("help")?.focus({ preventScroll: true });
    },
    key(event) {
      if (event.key !== "Escape" || !this.target) return;
      if (document.querySelector(".q-menu, .q-dialog__inner")) return; // Escape closes that one
      this.$emit("leave");
    },
    element(name) {
      const all = document.querySelectorAll(`[data-tour="${name}"]`);
      return [...all].find((e) => e.getClientRects().length);
    },
    follow(now) {
      this.frame = requestAnimationFrame(this.follow);
      const card = this.$refs.card;
      const goal = this.element(this.target);
      this.found = Boolean(goal);
      if (goal && this.since === null) {
        this.since = now;
        const focused = document.activeElement;
        if (!card.contains(focused) || !focused.getClientRects().length)
          card.querySelector("[data-tour-next]")?.focus({ preventScroll: true });
      }
      if (goal && now - this.since < SETTLE) this.reveal(goal);
      this.place(goal?.getBoundingClientRect(), Boolean(goal?.closest(".q-header")));
    },
    // The part of the window that the page's header leaves free.
    room() {
      const { clientWidth: right, clientHeight: bottom } = document.documentElement;
      return { right, bottom, top: document.querySelector(".q-header")?.offsetHeight ?? 0 };
    },
    // Scroll no further than needed to see the element and, if it goes below, the card.
    reveal(goal) {
      if (goal.closest(".q-header")) return window.scrollTo(0, 0);
      const box = goal.getBoundingClientRect();
      const room = this.room();
      const { offsetWidth: w, offsetHeight: h } = this.$refs.card;
      const beside = Math.max(box.left, room.right - box.right) >= w + 2 * GAP;
      const least = box.bottom + window.scrollY + (beside ? 0 : h + GAP) + GAP - room.bottom;
      const most = box.top + window.scrollY - room.top - GAP;
      window.scrollTo(0, Math.max(0, Math.min(least, most)));
    },
    // Put the card on the side of the element where it covers least of it.
    place(box, inHeader) {
      const { ring, card } = this.$refs;
      const room = this.room();
      const { offsetWidth: w, offsetHeight: h } = card;
      const fit = ([x, y]) => [
        Math.max(GAP, Math.min(x, room.right - w - GAP)),
        Math.max(room.top + GAP, Math.min(y, room.bottom - h - GAP)),
      ];
      let spot = fit([(room.right - w) / 2, room.bottom]);
      if (box) {
        const pad = 5;
        ring.style.left = `${box.left - pad}px`;
        ring.style.top = `${box.top - pad}px`;
        ring.style.width = `${box.width + 2 * pad}px`;
        ring.style.height = `${box.height + 2 * pad}px`;
        const below = [box.left, box.bottom + GAP];
        const covered = ([x, y]) =>
          Math.max(0, Math.min(x + w, box.right) - Math.max(x, box.left)) *
          Math.max(0, Math.min(y + h, box.bottom) - Math.max(y, box.top));
        const spots = [
          ...(inHeader ? [below] : []),
          [box.right + GAP, box.top],
          [box.left - w - GAP, box.top],
          below,
          [box.left, box.top - h - GAP],
        ].map(fit);
        spot = spots.reduce((best, next) => (covered(next) < covered(best) ? next : best));
      }
      card.style.left = `${spot[0]}px`;
      card.style.top = `${spot[1]}px`;
    },
  },
};
