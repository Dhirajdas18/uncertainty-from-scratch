# Uncertainty from scratch

A neural network trained on 8 kinds of clothing still answers "99% sure" when shown a bag it has
never seen. This project builds, from scratch in NumPy, the tools that let it say "I don't know"
instead: entropy, a five-network ensemble, Monte Carlo dropout, temperature scaling and a
threshold for refusing to answer. Every piece is checked against PyTorch or scikit-learn.

## Features

- [ ] One network, too sure
- [ ] Measuring "unsure"
- [ ] Five networks vote
- [ ] Monte Carlo dropout
- [ ] Temperature scaling
- [ ] Saying "I don't know"

## Licence

MIT
