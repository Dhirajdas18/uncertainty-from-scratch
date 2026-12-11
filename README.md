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
- [x] Measuring "unsure": entropy and AUROC by hand; equal to scipy and scikit-learn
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

### Measuring "unsure": entropy and AUROC

Top probability looks at one number. **Entropy** looks at the whole answer: how spread out the 8
probabilities are.

$$H(p) = -\sum_{k=1}^{8} p_k \ln p_k$$

It is 0 when all the probability sits on one class, and $\ln 8 \approx 2.08$ when it is spread
evenly over all 8.

<a href="docs/img/t2_entropy.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t2_entropy.png"><img src="docs/img/t2_entropy.gif" alt="Histograms of entropy for seed 0: 47% of seen test items sit in the lowest bin near 0, while never-seen items spread from 0 to about 1.6 with a peak near 0.75"></picture></a>

To score how well a measure spots never-seen items we use **AUROC**: the chance that a random
never-seen item gets a more unsure score than a random seen item (ties count half). 0.5 is a coin
flip, 1.0 is perfect. It needs no threshold, so nothing has to be chosen.

<a href="docs/img/t2_roc.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t2_roc.png"><img src="docs/img/t2_roc.gif" alt="ROC curves for seed 0: entropy AUROC 0.802 slightly above top probability 0.787, both well above the chance diagonal"></picture></a>

- **Entropy AUROC 0.761** over 25 networks (0.677 to 0.815). Top probability: 0.746
  (0.664 to 0.799). Entropy is ahead on all 25 networks, but by little.
- The post this project follows reports 0.73 for one network: the same ballpark.
- Mean entropy is 0.27 on seen test items and 0.61 on never-seen ones. Never-seen items are more
  unsure on average, but the two groups overlap a lot: a single network cannot tell them apart well.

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
uv run unc report 2                # entropy and AUROC for the same 25 networks (seconds)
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
| `unc/metrics.py` | Accuracy, share of answers above a confidence level, entropy, AUROC (rank formula) and the ROC curve |
| `unc/report.py`, `unc/cli.py` | `unc report <topic>` and `unc train`: charts and the numbers behind them in `docs/` |
| `site/mlp.js` | The forward pass in JavaScript for the live lab, tested against NumPy through Node |

- **Never-seen classes are only scored.** Every setting is fixed in advance or chosen on the
  5,000 held-back pictures of the 8 seen classes.
- **No lucky seed.** Every number is over 25 networks, with the range.
- Idea from a post by Neuron ("Make AI say I don't know"); data, code and numbers here are our own.

MIT licence.
