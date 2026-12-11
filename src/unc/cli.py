import argparse
import time

from unc import report, train


def main() -> None:
    ap = argparse.ArgumentParser(prog="unc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train one network and print validation per epoch")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int)
    r = sub.add_parser("report", help="write docs/img and docs/data for a topic")
    r.add_argument("topic", type=int, choices=[1, 2, 3, 4, 5, 6])
    r.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()
    if args.cmd == "report":
        res = getattr(report, f"topic{args.topic}")(animate=not args.no_gif)
        print({k: v for k, v in res.items() if k != "worst"})
    if args.cmd == "train":
        start = time.perf_counter()
        _, hist = train.train(args.seed, args.epochs)
        for h in hist:
            print(f"epoch {h['epoch']:2d}  train {h['train_loss']:.4f}  "
                  f"val loss {h['val_loss']:.4f}  val acc {h['val_acc']:.4f}")
        print(f"{time.perf_counter() - start:.1f} s")
