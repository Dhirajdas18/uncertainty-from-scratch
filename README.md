# Uncertainty from scratch

A network trained on 8 kinds of clothing still answers "99% sure" when shown a bag it has never
seen. This repo builds, from scratch in NumPy, the tools that let it say "I don't know" instead:
entropy, a five-network ensemble, Monte Carlo dropout, temperature scaling and a threshold for
refusing to answer. Every piece is checked against PyTorch or scikit-learn.

**Live lab:** [dhirajdas18.github.io/uncertainty-from-scratch](https://dhirajdas18.github.io/uncertainty-from-scratch/):
pick one of 100 test pictures, including trousers and bags the network never saw, and watch it,
running in your browser, name one of its 8 classes and say how sure it is.

## Features

- [x] One network, too sure: an MLP with backpropagation and Adam; same gradients and Adam steps as PyTorch to 1e-10
- [ ] Measuring "unsure"
- [ ] Five networks vote
- [ ] Monte Carlo dropout
- [ ] Temperature scaling
- [ ] Saying "I don't know"

## Findings

### The setup: two classes it never sees

Fashion-MNIST has 70,000 greyscale pictures of clothing, 28×28 pixels, in 10 classes. Trousers
and bags are taken out of training. The network learns the other 8 (T-shirt, pullover, dress,
coat, sandal, shirt, sneaker, ankle boot) from 43,000 pictures; 5,000 more are held back to choose
settings. It is scored on the 8,000 test pictures of those 8 classes and on the 2,000 test
trousers and bags, which it has never seen. Nothing is ever chosen using the trousers and bags.

```
picture 784 → dense 256 → ReLU → dense 256 → ReLU → dense 8 → softmax
```

268,808 weights. Softmax turns the 8 outputs $z_k$ into probabilities that always add up to 1:

$$p_k = \frac{e^{z_k}}{\sum_{j=1}^{8} e^{z_j}}$$

So the network has no way to answer "none of these". Shown a bag, it must split 100% over 8
classes of clothing, and nothing stops it from putting nearly all of it on one.

### One network is ≥ 90% sure about a third of the things it never saw

<a href="docs/img/t1_confidence.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t1_confidence.png"><img src="docs/img/t1_confidence.gif" alt="Histogram of the top answer's confidence on 2,000 never-seen trousers and bags for one network: the tallest bars are at 0.9 to 1.0; 24.9% are at least 90% sure"></picture></a>

Trained with Adam (learning rate 0.001), batch 128, for 8 epochs: the epoch where the loss on the
5,000 held-back pictures was lowest over a 40-epoch run of seed 0. The rule was fixed before any
never-seen picture was scored. Then 25 networks, one per seed.

- **86.5% accuracy** on the 8 seen classes (85.2% to 87.2% over 25 networks).
- **35.3% of never-seen trousers and bags get an answer that is at least 90% sure**
  (20.1% to 52.1% over 25 networks). The network above, seed 0, is at 24.9%. On seen test
  pictures the share is 69.1%.
- The one-network figure in the post that inspired this project is 27.3%, inside our range.
  Which seed you get matters a lot: one network's confidence on new things is partly luck.

<a href="docs/img/t1_examples.png"><img src="docs/img/t1_examples.png" alt="The 10 never-seen items the network is most sure about: bags called sandal, sneaker or pullover, trousers called coat or dress, all at 99.9% or more"></a>

### The NumPy network and PyTorch agree

- The loss, every gradient and three Adam steps (batches of 128, 128 and 120) match PyTorch to
  1e-10 in float64 (tests). A finite-difference check confirms the gradients without PyTorch.
- The browser version (`site/mlp.js`) is tested against NumPy through Node. The lab ships its
  weights in float16 (717 KB); on all 100 lab pictures that gives the same top class as float32.

## Quick start

```bash
uv sync
UNC_DOWNLOAD=1 uv run pytest -q    # first run fetches Fashion-MNIST (pinned by SHA-256)
uv run unc train --seed 0          # one network, validation score per epoch (about 2 seconds)
uv run unc report 1                # trains 25 networks if not cached (about 40 seconds), rebuilds docs/
```

```python
from unc import data, mlp, train

s = data.splits()                       # train / val / test_seen / test_unseen
p = train.get(0)                        # seed 0: cached in runs/, or trained
P = mlp.predict_proba(p, s["test_unseen"][0])
(P.max(1) >= 0.9).mean()                # share of never-seen items it is 90% sure about
```

## Design

| Module | What it does |
|---|---|
| `unc/data.py` | Loads Fashion-MNIST (official files, pinned by SHA-256), holds out trousers and bags, fixed 43,000 / 5,000 split |
| `unc/mlp.py` | The network in NumPy: forward, softmax log loss, backpropagation, PyTorch's Adam step |
| `unc/train.py` | Mini-batch training; weights cached per seed and per settings in `runs/` |
| `unc/metrics.py` | Accuracy and the share of answers above a confidence level |
| `unc/report.py`, `unc/cli.py` | `unc report <topic>` and `unc train`: charts and the numbers behind them in `docs/` |
| `site/mlp.js` | The forward pass in JavaScript for the live lab, tested against NumPy through Node |

- **Never-seen classes are only scored.** Every setting is fixed in advance or chosen on the
  5,000 held-back pictures of the 8 seen classes.
- **No lucky seed.** Every number is over 25 networks, with the range.
- Idea from a post by Neuron ("Make AI say I don't know"); data, code and numbers here are our own.

MIT licence.
