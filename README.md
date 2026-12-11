# Uncertainty from scratch

A network trained on 8 kinds of clothing still answers "99% sure" when shown a bag it has never
seen. This repo builds, from scratch in NumPy, the tools that let it say "I don't know" instead:
entropy, a five-network ensemble, Monte Carlo dropout, temperature scaling and a threshold for
refusing to answer. Every piece is checked against PyTorch or scikit-learn.

**Live lab:** [dhirajdas18.github.io/uncertainty-from-scratch](https://dhirajdas18.github.io/uncertainty-from-scratch/):
pick one of 100 test pictures, including trousers and bags the networks never saw, and watch one
network, then five voting, name one of their 8 classes and say how sure they are, and move the
line above which they say "I don't know", all in your browser.

## Features

- [x] One network, too sure: an MLP with backpropagation and Adam; same gradients and Adam steps as PyTorch to 1e-10
- [x] Measuring "unsure": entropy and AUROC by hand; equal to scipy and scikit-learn
- [x] Five networks vote: a deep ensemble, its entropy split into "each network unsure" and "networks disagree"
- [x] Monte Carlo dropout: one network, dropout kept on at test time, 5 passes averaged; equal to PyTorch with the same mask
- [x] Temperature scaling: one number T fitted on seen validation; calibration error and reliability diagrams by hand; fit equal to PyTorch LBFGS
- [x] Saying "I don't know": a threshold fixed on seen pictures only; how many seen pictures still get an answer, the mistakes left, and the never-seen ones caught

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

### Five networks vote

Train the same network 5 times from different random starts and average their answers:

$$\bar p = \frac{1}{5}\sum_{m=1}^{5} p_m$$

Where the five agree, $\bar p$ stays sharp. Where they disagree, it spreads out. Its entropy
$H(\bar p)$ splits into two parts: the average of each network's own entropy ("each network is
unsure", the picture itself is ambiguous) and what is left over ("the networks disagree", the
mutual information), which is never negative:

$$H(\bar p) = \underbrace{\frac{1}{5}\sum_{m} H(p_m)}_{\text{each unsure}} + \underbrace{\Big(H(\bar p) - \frac{1}{5}\sum_{m} H(p_m)\Big)}_{\text{disagree}}$$

<a href="docs/img/t3_confidence.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t3_confidence.png"><img src="docs/img/t3_confidence.gif" alt="Histogram of top-answer confidence on 2,000 never-seen items: one network (grey bars) piles up near 1.0 with 24.9% at least 90% sure; five networks (orange line) move mass toward 0.5 to 0.75, 17.0% at least 90% sure"></picture></a>

The chart compares network 0 with the ensemble of networks 0–4. The table below uses every
network: same 2,000 never-seen items, same test, five headline ensembles (seeds 0–4, 5–9, …, 20–24)
against all 25 single networks:

| | 1 network (25) | 5 networks (5 ensembles) |
|---|---|---|
| never-seen items ≥ 90% sure | 35.3% (20.1–52.1) | **22.1%** (17.0–25.4) |
| AUROC spotting never-seen, entropy | 0.761 (0.677–0.815) | **0.806** (0.797–0.816) |
| AUROC, "networks disagree" part only | – | **0.845** (0.821–0.879) |
| AUROC, "each unsure" part only | – | 0.783 (0.763–0.796) |
| accuracy on the 8 seen classes | 86.5% | 87.8% |
| log loss on seen classes | 0.385 | 0.337 |

- **Every ensemble beats the average of its own 5 members** on AUROC (5 of 5), and is ≥ 90% sure
  on fewer never-seen items than its members on average (5 of 5). It beats its *best* member on
  AUROC in 3 of 5.
- **Disagreement is the best signal:** never-seen items are where networks that each sound sure
  name different classes.
- **It costs nothing on known items:** accuracy and log loss on the seen classes improve too.
- The post reports 27.3% → 16.7% and AUROC 0.73 → 0.80. Ours: 35.3% → 22.1% and 0.761 → 0.806.

<a href="docs/img/t3_votes.png"><img src="docs/img/t3_votes.png" alt="Three never-seen bags: network 1 is 99% or more sure of pullover or coat; the other networks vote pullover, coat, T-shirt or dress, and the five together are 58 to 74% sure"></a>

<a href="docs/img/t3_size.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t3_size.png"><img src="docs/img/t3_size.gif" alt="Against ensemble size 1 to 10: the share of never-seen items at least 90% sure falls from 35% to about 22% by 5 networks then flattens; AUROC rises from 0.76 to about 0.81 by 5 to 6 networks then flattens"></picture></a>

Most of the gain comes from the first 2 to 3 extra networks; beyond 5 it flattens. (Disjoint groups
from 25 networks: 25 groups of 1, 12 of 2, … 2 of 10, so the ranges for large ensembles rest on
few groups.)

### Monte Carlo dropout: one network, five passes

Training 5 networks costs 5 trainings. **Dropout** switches off a random share of the hidden units
on every training step (here 30%), and scales the rest up so the average stays the same:

$$h \leftarrow h \cdot \frac{m}{1-r}, \qquad m \sim \text{Bernoulli}(1-r)$$

**Monte Carlo dropout** keeps it switched on at test time: each pass drops a different random 30%,
so one trained network gives several slightly different answers, averaged like an ensemble.
The rate (0.1, 0.2, 0.3 or 0.5) and the number of epochs were chosen on the 5,000 held-back seen
pictures (log loss of 5 averaged passes, seed 0): rate 0.3, 28 epochs.

<a href="docs/img/t4_methods.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t4_methods.png"><img src="docs/img/t4_methods.gif" alt="Four methods, mean and range: never-seen items at least 90% sure is 35.3% for 1 network, 35.2% for a dropout network with dropout off, 27.1% for 5 dropout passes and 22.1% for 5 networks; AUROC is 0.761, 0.775, 0.790 and 0.806"></picture></a>

| | 1 network | dropout network, dropout off | **1 dropout network, 5 passes** | 5 networks |
|---|---|---|---|---|
| never-seen ≥ 90% sure | 35.3% | 35.2% | **27.1%** (17.6–30.6) | 22.1% |
| AUROC, entropy | 0.761 | 0.775 | **0.790** (0.772–0.814) | 0.806 |
| AUROC, "passes disagree" part | – | – | 0.808 | 0.845 |
| seen accuracy | 86.5% | 87.7% | 87.4% | 87.8% |
| seen log loss (lower is better) | 0.385 | 0.365 | 0.360 | 0.337 |
| training (epochs) | 8 | 28 | 28 | 5 × 8 = 40 |
| passes per picture | 1 | 1 | 5 | 5 |

Over 5 dropout networks (mean and range), the same items and the same test as the 5-network section above.

- **Dropout alone does little for never-seen items** (35.2% vs 35.3% sure); the gain comes from the
  passes: 5 passes bring it to 27.1%, about 60% of the way to the 5-network ensemble.
- **More passes help, up to a point:** at 50 passes the AUROC nearly reaches the ensemble's (0.805
  vs 0.806), but the share of never-seen items ≥ 90% sure stays at 25.2%, above the ensemble's 22.1%.
- **Cheaper to train, not to run:** 28 epochs instead of 40, but every picture still needs 5 passes.

<a href="docs/img/t4_passes.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t4_passes.png"><img src="docs/img/t4_passes.gif" alt="Against the number of dropout passes from 1 to 50: the share of never-seen items at least 90% sure falls from 42% to 25%, staying above the 5-network line at 22%; AUROC rises from 0.74 to 0.805, nearly reaching the 5-network line at 0.806 at 50 passes"></picture></a>

### Temperature scaling: honest on seen items, no better at spotting new ones

A network is **calibrated** when "80% sure" is right 80% of the time. **Calibration error (ECE)**
sorts the seen test pictures into 15 bins by how sure the network is, and averages the gap between
how sure it says it is and how often it is right (weighted by how many pictures are in each bin).

**Temperature scaling** divides the network's scores (logits $z$) by one number $T$ before softmax:

$$p = \text{softmax}(z / T)$$

$T > 1$ softens every answer and $T < 1$ sharpens it. The top class never changes, so accuracy stays
the same. $T$ is fitted on the 5,000 held-back seen pictures by minimising log loss (Newton's method on
$1/T$, where log loss is convex; equal to PyTorch's LBFGS fit in the tests). For an ensemble the
scores are $\log \bar p$.

<a href="docs/img/t5_reliability.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t5_reliability.png"><img src="docs/img/t5_reliability.gif" alt="Reliability diagram: one network (seed 0): its accuracy sits below its confidence in most bins (ECE 2.7%); after temperature it follows the diagonal (ECE 1.1%). The 5-network ensemble (seeds 0–4) is already on the diagonal (ECE 1.0%) and barely changes (0.9%)"></picture></a>

<a href="docs/img/t5_effect.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t5_effect.png"><img src="docs/img/t5_effect.gif" alt="Four methods, mean and range: seen calibration error 3.2%, 1.2%, 1.0%, 0.9%; never-seen at least 90% sure 35.3%, 25.4%, 22.1%, 21.7%; AUROC 0.761, 0.773, 0.806, 0.806 for 1 network, 1 network + T, 5 networks, 5 networks + T"></picture></a>

| | 1 network | **1 network + T** | 5 networks | 5 networks + T |
|---|---|---|---|---|
| fitted T | – | **1.24** (1.11–1.40) | – | 1.01 (0.99–1.03) |
| seen calibration error (ECE) | 3.2% | **1.2%** | 1.0% | 0.9% |
| seen log loss | 0.385 | **0.369** | 0.337 | 0.336 |
| seen accuracy | 86.5% | 86.5% | 87.8% | 87.8% |
| seen ≥ 90% sure | 69.1% | **62.5%** | 65.0% | 64.6% |
| never-seen ≥ 90% sure | 35.3% | **25.4%** (12.3–42.7) | 22.1% | 21.7% |
| AUROC, entropy | 0.761 | **0.773** (0.691–0.836) | 0.806 | 0.806 |

Single networks: mean and range over 25; ensembles: over 5 disjoint groups of 5. Same test items as
topics 1–4.

- **One network is a little overconfident on seen pictures** (T = 1.24 > 1). Temperature cuts its
  calibration error from 3.2% to 1.2%, about the ensemble's level, and accuracy does not move.
- **The ensemble needs no temperature** (T = 1.01): averaging 5 networks already calibrated it.
- **Fewer never-seen items look ≥ 90% sure (35.3% → 25.4%), mostly because every answer got
  softer:** seen items ≥ 90% sure fall too (69.1% → 62.5%), though by less. How well the network
  *ranks* never-seen items as less sure improves only a little (AUROC 0.761 → 0.773, still below
  the ensemble's 0.806). Temperature fixes how sure the network says it
  is about what it knows; it does not teach it to recognise what it has never seen.

### Saying "I don't know"

Each method answers only when its entropy is at or below a threshold; above it, it says "I don't
know". The rule is fixed in advance on the 5,000 held-back seen pictures alone: the threshold is
the entropy that 95% of them stay under. Then, on the test pictures: how many seen pictures still
get an answer, how many of those answers are wrong, and how many trousers and bags get "I don't know".

<a href="docs/img/t6_methods.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t6_methods.png"><img src="docs/img/t6_methods.gif" alt="Five methods at the 95% rule, mean and range: all answer about 94.5% of seen pictures; mistakes among answers 11.1% for 1 network, 11.2% with T, 10.3% for MC dropout, 9.8% for 5 networks with or without T; never-seen caught 23.4%, 26.3%, 29.4%, 30.9% and 31.2%"></picture></a>

| at the 95% rule | 1 network | 1 network + T | 1 dropout network, 5 passes | **5 networks** | 5 networks + T |
|---|---|---|---|---|---|
| seen pictures answered | 94.4% | 94.4% | 94.5% | **94.5%** | 94.5% |
| mistakes among answered | 11.1% | 11.2% | 10.3% | **9.8%** | 9.8% |
| trousers and bags caught | 23.4% (17.0–31.4) | 26.3% (19.1–35.3) | 29.4% (28.2–32.0) | **30.9%** (29.2–33.1) | 31.2% (29.9–33.0) |

Single networks: 25; MC dropout: 5 dropout networks; ensembles: 5 disjoint groups of 5.

<a href="docs/img/t6_curve.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t6_curve.png"><img src="docs/img/t6_curve.gif" alt="As the share of seen pictures answered falls from 100% to 50%, mistakes among answers fall from about 13% to 1% and never-seen pictures caught rise from 0% to over 85%; 5 networks (orange) make fewer mistakes than 1 network over most of the range and catch the most near the 95% rule (seed 0, dropout net 0, group 0–4)"></picture></a>

- **At the 95% rule, the two 5-network methods make the fewest mistakes and catch the most
  never-seen pictures** (table; with and without T they are within 0.3 points); along the curve
  5 networks stay below 1 network on mistakes. MC dropout is in between. Temperature helps one
  network catch a little more (23.4% → 26.3%) but not make fewer mistakes; for 5 networks it
  changes almost nothing (the threshold moves with T, so mostly the ordering of pictures decides).
- **Even the best method still answers about 69% of the trousers and bags at this rule.** They look
  like confident clothing to networks that never saw them. Answering fewer seen pictures catches
  more (the right chart), at the cost of saying "I don't know" to ordinary ones.
- The rule hits 95% on the held-back pictures and 94.4–94.5% on the test pictures.

### All methods side by side

| | 1 network | 1 network + T | 1 dropout network, 5 passes | 5 networks | 5 networks + T |
|---|---|---|---|---|---|
| seen accuracy | 86.5% | 86.5% | 87.4% | 87.8% | 87.8% |
| seen calibration error | 3.2% | 1.2% | – | 1.0% | 0.9% |
| never-seen ≥ 90% sure | 35.3% | 25.4% | 27.1% | 22.1% | 21.7% |
| AUROC, entropy | 0.761 | 0.773 | 0.790 | 0.806 | 0.806 |
| never-seen caught at the 95% rule | 23.4% | 26.3% | 29.4% | 30.9% | 31.2% |
| training (epochs) / passes per picture | 8 / 1 | 8 / 1 | 28 / 5 | 40 / 5 | 40 / 5 |

From [t3](docs/data/t3.json), [t4](docs/data/t4.json), [t5](docs/data/t5.json) and
[t6](docs/data/t6.json); "–": not measured. Five networks are the most honest about what they
have never seen; one dropout network gets part of the way for one training run; temperature makes
one network's confidence honest on what it knows, not on what it doesn't. The same idea carries
to other models scored on uncertain data: several models that disagree are a signal to hold back.

### The NumPy network and PyTorch agree

- The loss, every gradient (also with a dropout mask) and three Adam steps (batches of 128, 128
  and 120) match PyTorch to 1e-10 in float64 (tests). A finite-difference check confirms the gradients without PyTorch.
- The browser version (`site/mlp.js`) is tested against NumPy through Node, one network and the
  five-network average. The lab ships 5 networks in float16 (717 KB each); on all 100 lab pictures
  that gives the same top class as float32, except one near-tie (40.98% against 40.98%).

## Quick start

```bash
uv sync
UNC_DOWNLOAD=1 uv run pytest -q    # first run fetches Fashion-MNIST (pinned by SHA-256)
uv run unc train --seed 0          # one network, validation score per epoch (about 2 seconds)
uv run unc report 1                # trains 25 networks if not cached (about 40 seconds), rebuilds docs/
uv run unc report 2                # entropy and AUROC for the same 25 networks (seconds)
uv run unc report 3                # 1 network against 5, and ensemble sizes 1 to 10 (seconds)
uv run unc report 4                # trains 5 dropout networks if not cached (about 40 seconds), then compares
uv run unc report 5                # fits a temperature per network and per ensemble (seconds)
uv run unc report 6                # the "I don't know" rule for all five methods (under a minute)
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
| `unc/mlp.py` | The network in NumPy: forward, inverted dropout, softmax log loss, backpropagation, PyTorch's Adam step |
| `unc/train.py` | Mini-batch training; weights cached per seed and per settings in `runs/` |
| `unc/metrics.py` | Accuracy, share of answers above a confidence level, entropy, AUROC (rank formula), the ROC curve, log loss, reliability bins and calibration error (ECE) |
| `unc/ensemble.py` | Averages networks' probabilities and splits the entropy into each-unsure and disagree |
| `unc/mcdropout.py` | Monte Carlo dropout: T passes of one network with dropout kept on |
| `unc/temperature.py` | Temperature scaling: fit one T on seen validation (Newton on 1/T), scale logits |
| `unc/abstain.py` | Saying "I don't know": threshold from seen validation, answered share, mistakes, never-seen caught, the curve |
| `unc/report.py`, `unc/cli.py` | `unc report <topic>` and `unc train`: charts and the numbers behind them in `docs/` |
| `site/mlp.js` | The forward pass in JavaScript for the live lab, tested against NumPy through Node |

- **Never-seen classes are only scored.** Every setting is fixed in advance or chosen on the
  5,000 held-back pictures of the 8 seen classes.
- **No lucky seed.** Every number is over 25 networks, with the range.
- Idea from a post by Neuron ("Make AI say I don't know"); data, code and numbers here are our own.

MIT licence.
