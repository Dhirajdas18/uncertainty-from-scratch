import { average, decodeWeights, dropoutMasks, entropy, forward, softmax } from "./mlp.js";

const CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"];
const SEEN_NAMES = ["T-shirt", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Ankle boot"];
const SURE = 0.9;
const MAX_H = Math.log(8);
const DROPOUT_RATE = 0.3;
const PASSES = 5;
const $ = (id) => document.getElementById(id);

function toPixels(b64) {
  const bin = atob(b64);
  return Float32Array.from({ length: 784 }, (_, i) => bin.charCodeAt(i) / 255);
}

function draw(canvas, px) {
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(28, 28);
  for (let k = 0; k < 784; k++) {
    const v = Math.round(255 - px[k] * 255); // dark clothing on white, as in the charts
    img.data.set([v, v, v, 255], 4 * k);
  }
  ctx.putImageData(img, 0, 0);
}

const pct = (p) => (p >= 0.9995 ? ">99.9%" : `${(100 * p).toFixed(1)}%`); // never a rounded 100%

function showTop(probs) {
  const order = [...probs.keys()].sort((a, b) => probs[b] - probs[a]).slice(0, 3);
  $("top").innerHTML = order.map((k) =>
    `<li><span>${SEEN_NAMES[k]}</span><span class="bar"><span style="transform:scaleX(${probs[k]})"></span></span>` +
    `<span class="p">${pct(probs[k])}</span></li>`).join("");
  return order[0];
}

function message(probs, best, label, seen) {
  const p = probs[best], name = SEEN_NAMES[best], sure = p >= SURE;
  if (!seen) {
    return sure
      ? `It says ${name}, ${pct(p)} sure, about a ${CLASSES[label].toLowerCase()} it has never seen: confident and wrong.`
      : `It says ${name}, only ${pct(p)} sure. It has never seen a ${CLASSES[label].toLowerCase()}, so any answer is wrong.`;
  }
  const right = name === CLASSES[label];
  return `It says ${name}, ${pct(p)} sure: ${right ? "right" : `wrong, it is a ${CLASSES[label].toLowerCase()}`}.`;
}

async function main() {
  const [items, temp, rule, wd, ...ws] = await Promise.all([
    fetch("data/items.json").then((r) => r.json()),
    fetch("data/temperature.json").then((r) => r.json()),
    fetch("data/threshold.json").then((r) => r.json()),
    fetch("weights/d0.json").then((r) => r.json()),
    ...[0, 1, 2, 3, 4].map((s) => fetch(`weights/s${s}.json`).then((r) => r.json())),
  ]);
  const nets = ws.map(decodeWeights);
  const dnet = decodeWeights(wd);
  const mode = () => document.querySelector('input[name="mode"]:checked').value;
  const params = nets[0];
  const pics = items.b64.map(toPixels);
  const tau = () => Number($("tau").value);
  // entropy of every shipped picture for 1 network (s0) and 5 networks, for the counts
  const h1 = pics.map((x) => entropy(softmax(forward(params, x))));
  const h5 = pics.map((x) => entropy(average(nets.map((p) => softmax(forward(p, x))))));
  const buttons = pics.map((px, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("aria-pressed", "false");
    b.setAttribute("aria-label", `test picture ${items.index[i]}, ${CLASSES[items.label[i]]}${items.seen[i] ? "" : ", never seen in training"}`);
    if (!items.seen[i]) b.classList.add("never");
    const c = document.createElement("canvas");
    c.width = c.height = 28;
    draw(c, px);
    b.append(c);
    b.addEventListener("click", () => pick(i));
    $("photos").append(b);
    return b;
  });
  let current = -1;
  function pick(i) {
    if (current >= 0) buttons[current].setAttribute("aria-pressed", "false");
    current = i;
    buttons[i].setAttribute("aria-pressed", "true");
    draw($("big"), pics[i]);
    $("big").setAttribute("aria-label", `Test picture ${items.index[i]}, enlarged`);
    $("f-index").textContent = `#${items.index[i]} of the 10,000 test pictures`;
    $("f-true").textContent = CLASSES[items.label[i]];
    $("f-seen").innerHTML = items.seen[i] ? "yes" : '<span class="tag never">never seen</span>';
    const calibrated = $("calib").checked;
    const T = calibrated ? temp.s0 : 1; // temperature: softer scores, same top class
    const probs = softmax(forward(params, pics[i]).map((z) => z / T));
    $("sure").hidden = Math.max(...probs) < SURE;
    const h = entropy(probs);
    $("h-bar").style.transform = `scaleX(${h / MAX_H})`;
    $("h-val").textContent = `${h.toFixed(2)} of max ${MAX_H.toFixed(2)}`;
    const cal = calibrated ? " (calibrated, T = " + T.toFixed(2) + ")" : "";
    const one = `${message(probs, showTop(probs), items.label[i], items.seen[i])}${cal} Entropy ${h.toFixed(2)} of max ${MAX_H.toFixed(2)}.`;
    const mc = mode() === "mc";
    // dropout passes: masks seeded by picture and pass, so the same picture gives the same passes
    const all = mc
      ? Array.from({ length: PASSES }, (_, t) =>
        softmax(forward(dnet, pics[i], dropoutMasks(items.index[i] * 7919 + t * 104729 + 1, DROPOUT_RATE))))
      : nets.map((p) => softmax(forward(p, pics[i])));
    $("votes-title").textContent = mc
      ? "One dropout network, 5 passes (a different random 30% of units off each time)"
      : "Five networks vote (trained the same way, different random start)";
    const avg = average(all);
    const top = avg.indexOf(Math.max(...avg));
    const votes = all.map((p) => p.indexOf(Math.max(...p)));
    $("votes").innerHTML = all.map((p, m) =>
      `<li class="${votes[m] === top ? "agree" : ""}">${SEEN_NAMES[votes[m]]} ${pct(Math.max(...p))}</li>`).join("");
    const total = entropy(avg);
    const each = all.reduce((s, p) => s + entropy(p), 0) / all.length;
    $("e-bar").style.transform = `scaleX(${avg[top]})`;
    $("e-top").textContent = `${SEEN_NAMES[top]} ${pct(avg[top])}`;
    $("e-h-bar").style.transform = `scaleX(${total / MAX_H})`;
    $("e-h").textContent = `${total.toFixed(2)} of max ${MAX_H.toFixed(2)}`;
    const split = `Of that entropy: ${each.toFixed(2)} because each ${mc ? "pass" : "network"} is unsure, ${Math.max(0, total - each).toFixed(2)} because they disagree.`;
    $("split").textContent = split;
    const agree = votes.filter((v) => v === top).length;
    const idk1 = h > tau(), idk5 = total > tau();
    $("idk1").hidden = !idk1;
    if (idk5) $("e-top").textContent = "I don’t know";
    const say = (idk) => (idk ? " Above the threshold: I don’t know." : "");
    $("readout").textContent = `${one}${say(idk1)} ${mc ? "Five dropout passes" : "Five networks"}: ${agree} of 5 say ${SEEN_NAMES[top]}; together ${pct(avg[top])} sure, entropy ${total.toFixed(2)}.${say(idk5)} ${split}`;
  }
  for (const r of document.querySelectorAll('input[name="mode"]')) r.addEventListener("change", () => pick(current));
  $("t-val").textContent = temp.s0.toFixed(2);
  $("calib").addEventListener("change", () => pick(current));
  function counts() {
    $("tau-val").textContent = tau().toFixed(2);
    const seen = items.seen.filter(Boolean).length, never = items.seen.length - seen;
    const line = (h) => {
      const answered = h.filter((v, i) => items.seen[i] && v <= tau()).length;
      const caught = h.filter((v, i) => !items.seen[i] && v > tau()).length;
      return `answers ${answered} of ${seen} seen, says “I don’t know” to ${caught} of ${never} never-seen`;
    };
    $("idk-count").textContent = `On the pictures below: 1 network ${line(h1)}; 5 networks ${line(h5)}.`;
  }
  $("rules").textContent = `1 network ${rule.s0.toFixed(2)}, 5 networks ${rule.ensemble.toFixed(2)}`;
  const reset = () => { $("tau").value = rule.ensemble.toFixed(2); counts(); pick(current); };
  // while dragging, keep the readout quiet; announce once, with the counts, when the slider stops
  $("tau").addEventListener("input", () => { $("readout").setAttribute("aria-live", "off"); counts(); pick(current); });
  $("tau").addEventListener("change", () => {
    $("readout").setAttribute("aria-live", "polite");
    $("readout").textContent += ` ${$("idk-count").textContent}`;
  });
  $("tau").value = rule.ensemble.toFixed(2);
  $("tau-reset").addEventListener("click", reset);
  counts();
  pick(items.seen.indexOf(false)); // open on a never-seen item: the point of the page
}

main().catch((e) => { $("readout").textContent = `Could not load the network: ${e.message}`; });
