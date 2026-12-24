// Mesma lógica de features.py e recognizer.py, em JavaScript.
// Um quadro é um Float32Array com x e y de 75 pontos: corpo, mão esquerda, mão direita.

export const FRAMES = 60;
export const POINTS = 75;
const PARTS = { pose: [0, 33], left: [33, 54], right: [54, 75] };
const UPPER_BODY = [0, 11, 12, 13, 14, 15, 16];
const STEP = 5;
const WINDOW_SECONDS = 4;

const present = (frame, [from, to]) => {
  for (let i = from * 2; i < to * 2; i++) if (frame[i] !== 0) return true;
  return false;
};

export const hasHand = (frame) => present(frame, PARTS.left) || present(frame, PARTS.right);

export function toFrame(results) {
  const frame = new Float32Array(POINTS * 2);
  const fill = (landmarks, [from, to]) => {
    if (!landmarks) return;
    for (let i = 0; i < to - from; i++) {
      frame[(from + i) * 2] = landmarks[i].x;
      frame[(from + i) * 2 + 1] = landmarks[i].y;
    }
  };
  fill(results.poseLandmarks, PARTS.pose);
  fill(results.leftHandLandmarks, PARTS.left);
  fill(results.rightHandLandmarks, PARTS.right);
  return frame;
}

export function resample(frames, n = FRAMES) {
  const step = (frames.length - 1) / (n - 1);
  return Array.from({ length: n }, (_, i) =>
    frames[i === n - 1 ? frames.length - 1 : Math.floor(i * step)]);
}

function median(values) {
  const v = Float64Array.from(values).sort();
  const half = v.length >> 1;
  return v.length % 2 ? v[half] : (v[half - 1] + v[half]) / 2;
}

export function tabular(frames) {
  // Referência do corpo: meio e largura dos ombros na sequência inteira.
  const xs = [], ys = [], widths = [];
  for (const f of frames) {
    const [lx, ly, rx, ry] = [f[22], f[23], f[24], f[25]];
    if (!lx && !ly && !rx && !ry) continue;
    xs.push((lx + rx) / 2);
    ys.push((ly + ry) / 2);
    widths.push(Math.hypot(lx - rx, ly - ry));
  }
  const cx = xs.length ? median(xs) : 0;
  const cy = ys.length ? median(ys) : 0;
  const width = widths.length ? Math.max(median(widths), 1e-3) : 1;

  const out = [];
  for (let t = 0; t < FRAMES; t += STEP) {
    const f = frames[t];
    const at = (p) => [(f[p * 2] - cx) / width, (f[p * 2 + 1] - cy) / width];
    const body = present(f, PARTS.pose);
    for (const p of UPPER_BODY) out.push(...(body ? at(p) : [0, 0]));
    for (const part of [PARTS.left, PARTS.right]) {
      const seen = present(f, part);
      if (!seen) {
        for (let i = 0; i < 45; i++) out.push(0);
        continue;
      }
      const [wx, wy] = at(part[0]);
      const shape = [];
      for (let p = part[0]; p < part[1]; p++) {
        const [x, y] = at(p);
        shape.push(x - wx, y - wy);
      }
      const size = Math.max(...shape.map(Math.abs)) + 1e-6;
      out.push(wx, wy, ...shape.map((v) => v / size), 1);
    }
  }
  return Float32Array.from(out);
}

export class Forest {
  constructor(buffer, sizes, classes) {
    const total = sizes.reduce((a, b) => a + b, 0);
    this.thresholds = new Float32Array(buffer, 0, total);
    this.columns = new Int16Array(buffer, total * 4, total);
    this.rights = new Uint16Array(buffer, total * 6, total);
    this.sizes = sizes;
    this.classes = classes;
  }

  predict(row) {
    const votes = new Array(this.classes.length).fill(0);
    let start = 0;
    for (const size of this.sizes) {
      let node = 0;
      while (this.columns[start + node] >= 0) {
        const i = start + node;
        node = row[this.columns[i]] <= this.thresholds[i] ? node + 1 : this.rights[i];
      }
      votes[-this.columns[start + node] - 1]++;
      start += size;
    }
    return votes.map((v) => v / this.sizes.length);
  }

  best(frames) {
    const probs = this.predict(tabular(frames));
    const confidence = Math.max(...probs);
    return { sign: this.classes[probs.indexOf(confidence)], confidence };
  }
}

export class Recognizer {
  constructor(best, threshold, { votes = 3, minHand = 0.25, every = 0.25 } = {}) {
    Object.assign(this, { best, threshold, votesNeeded: votes, minHand, every });
    this.reset();
  }

  reset() {
    this.frames = [];
    this.votes = [];
    this.next = -Infinity;
    this.detectedAt = null;
    this.lastHand = null;
  }

  get status() {
    if (this.detectedAt !== null) return "Abaixe as mãos";
    const last = this.frames.at(-1);
    return last && hasHand(last.frame) ? "Lendo o sinal" : "Faça um sinal";
  }

  update(frame, now) {
    if (this.detectedAt !== null) {
      if (hasHand(frame)) this.lastHand = now;
      if (now - this.lastHand < 0.7 && now - this.detectedAt < 3) return null;
      this.detectedAt = null;
    }
    this.frames.push({ now, frame });
    while (now - this.frames[0].now > WINDOW_SECONDS) this.frames.shift();
    if (now - this.frames[0].now <= 0.9 * WINDOW_SECONDS || now < this.next) return null;
    this.next = now + this.every;

    const window = this.frames.map((f) => f.frame);
    if (window.filter(hasHand).length / window.length < this.minHand) return this.#reject();
    const found = this.best(resample(window));
    if (found.confidence < this.threshold) return this.#reject();
    this.votes = [...this.votes, found.sign].slice(-this.votesNeeded);
    if (this.votes.length < this.votesNeeded || new Set(this.votes).size > 1) return null;
    this.reset();
    this.detectedAt = this.lastHand = now;
    return found;
  }

  #reject() {
    this.votes = [];
    return null;
  }
}

export function readExamples(buffer, info) {
  const raw = new Uint16Array(buffer);
  const size = POINTS * 2;
  return Object.fromEntries(info.classes.map((sign, s) => [sign,
    Array.from({ length: FRAMES }, (_, t) => {
      const start = (s * FRAMES + t) * size;
      return Float32Array.from(raw.subarray(start, start + size), (v) => (v ? v / info.scale - 1 : 0));
    })]));
}
