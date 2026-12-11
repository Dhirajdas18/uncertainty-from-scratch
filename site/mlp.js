// The network in the browser: same layers as unc/mlp.py. Weights arrive as base64 float16.
export const MEAN = 0.28575287;
export const STD = 0.35135278;
export const SIZES = { fc1: [256, 784], fc2: [256, 256], fc3: [8, 256] };

function half(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}

export function decodeWeights(w) {
  const p = {};
  for (const [k, { b64 }] of Object.entries(w)) {
    const bin = atob(b64);
    const out = new Float32Array(bin.length / 2);
    for (let i = 0; i < out.length; i++) out[i] = half(bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8));
    p[k] = out;
  }
  return p;
}

function dense(x, W, b, relu) {
  const n = b.length, m = x.length, out = new Float32Array(n);
  for (let o = 0; o < n; o++) {
    let s = b[o];
    for (let i = 0, r = o * m; i < m; i++) s += W[r + i] * x[i];
    out[o] = relu && s < 0 ? 0 : s;
  }
  return out;
}

// x: Float32Array(784), pixels in [0, 1]. Returns the 8 logits.
export function forward(p, x) {
  const z = x.map((v) => (v - MEAN) / STD);
  const h1 = dense(z, p["fc1.W"], p["fc1.b"], true);
  const h2 = dense(h1, p["fc2.W"], p["fc2.b"], true);
  return dense(h2, p["fc3.W"], p["fc3.b"], false);
}

export function softmax(logits) {
  const m = Math.max(...logits);
  const e = Array.from(logits, (v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

// Entropy in nats: 0 = certain, ln 8 ≈ 2.08 = all 8 classes equally likely.
export function entropy(probs) {
  return -probs.reduce((s, p) => (p > 0 ? s + p * Math.log(p) : s), 0);
}

// Average of several networks' probabilities (a deep ensemble's answer).
export function average(list) {
  return list[0].map((_, k) => list.reduce((s, p) => s + p[k], 0) / list.length);
}
