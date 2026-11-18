"""Command line: python -m covid_dnns <command> ...

  list-models                      the fifteen members and the ensemble orders
  train --model NAME               train one member and score it on the test split
  ensemble --method voting|stacking (--size N | --models A,B,...)
  make-synthetic --out DIR         write a small synthetic dataset
  quickcheck                       synthetic end-to-end run (about two minutes on a laptop CPU)
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
logging.getLogger("tensorflow").setLevel(logging.ERROR)


def _add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="TOML file of settings (see configs/)")
    p.add_argument("--data-dir")
    p.add_argument("--train-split")
    p.add_argument("--test-split")
    p.add_argument("--model-dir")
    p.add_argument("--results-dir")
    p.add_argument("--input-size", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--learning-rate", type=float)
    p.add_argument("--weights", help="'imagenet' (downloads weights) or 'none'")
    p.add_argument("--seed", type=int)


def _config(args):
    from .config import load_config
    keys = ["data_dir", "train_split", "test_split", "model_dir", "results_dir", "input_size",
            "epochs", "batch_size", "learning_rate", "weights", "seed"]
    return load_config(args.config, **{k: getattr(args, k) for k in keys})


def cmd_list_models(args) -> int:
    from . import registry
    for name, m in sorted(registry.MEMBERS.items()):
        print(f"{name:18s} batch size {m.batch_size or 8}")
    print("\nvoting order:  ", ", ".join(registry.VOTING_ORDER))
    print("stacking order:", ", ".join(registry.STACKING_ORDER))
    return 0


def cmd_train(args) -> int:
    from .metrics import format_summary
    from .train import train_member
    result = train_member(args.model, _config(args))
    print(format_summary(f"{args.model} on the test split", result["test"]))
    return 0


def cmd_ensemble(args) -> int:
    from . import registry
    from .metrics import format_summary
    from .train import run_ensemble
    names = args.models.split(",") if args.models else registry.ensemble_members(args.method, args.size)
    for n in names:
        registry.get_member(n)
    result = run_ensemble(args.method, names, _config(args))
    if "validation" in result:
        print(format_summary(f"{args.method} ({len(names)}) on the held-out part of train",
                             result["validation"]))
    print(format_summary(f"{args.method} ({len(names)}) on the test split", result["test"]))
    return 0


def cmd_make_synthetic(args) -> int:
    from .synthetic import make_dataset
    data_dir, train, test = make_dataset(args.out)
    print(f"images in {data_dir}, splits {train} and {test}")
    return 0


def cmd_quickcheck(args) -> int:
    """Synthetic data -> two members for one epoch -> voting -> stacking -> metrics."""
    from .config import load_config
    from .metrics import format_summary
    from .synthetic import make_dataset
    from .train import run_ensemble, train_member

    start = time.time()
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    data_dir, train_split, test_split = make_dataset(out)
    cfg = load_config(args.config, data_dir=str(data_dir), train_split=str(train_split),
                      test_split=str(test_split), model_dir=str(out / "models"),
                      results_dir=str(out / "results"), weights=args.weights,
                      epochs=args.epochs)
    members = args.models.split(",")
    print(f"[quickcheck] synthetic data in {data_dir}; members {members}; "
          f"input {cfg.input_size}px, {cfg.epochs} epoch(s), weights={cfg.weights}")
    for name in members:
        t = time.time()
        r = train_member(name, cfg, verbose=0)
        print(f"[quickcheck] trained {name} in {time.time() - t:.0f}s")
        print(format_summary(f"{name} (test)", r["test"]))
    for method in ("voting", "stacking"):
        r = run_ensemble(method, members, cfg)
        print(format_summary(f"{method} ensemble (test)", r["test"]))
    print(f"[quickcheck] finished in {time.time() - start:.0f}s; results in {out / 'results'}")
    print("[quickcheck] these numbers come from synthetic shapes and a short run: "
          "they show the pipeline runs, nothing about X-rays.")
    if cfg.weights is None:
        print("[quickcheck] with random frozen backbones the features are close to zero, so "
              "the members cannot learn; use --weights imagenet to see them learn.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m covid_dnns", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-models").set_defaults(func=cmd_list_models)

    p = sub.add_parser("train", help="train one member")
    p.add_argument("--model", required=True)
    _add_config_args(p)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("ensemble", help="voting or stacking over trained members")
    p.add_argument("--method", choices=["voting", "stacking"], required=True)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--size", type=int, default=3, help="first N members in the 2020 order")
    g.add_argument("--models", help="comma-separated member names")
    _add_config_args(p)
    p.set_defaults(func=cmd_ensemble)

    p = sub.add_parser("make-synthetic")
    p.add_argument("--out", default="runs/synthetic")
    p.set_defaults(func=cmd_make_synthetic)

    p = sub.add_parser("quickcheck")
    p.add_argument("--out", default="runs/quickcheck")
    p.add_argument("--config", default=str(Path(__file__).resolve().parent.parent
                                           / "configs" / "quickcheck.toml"))
    p.add_argument("--models", default="MobileNetV2,MobileNet")
    p.add_argument("--weights", help="'imagenet' to fetch pretrained backbones (about 26 MB "
                   "for the two default members); default 'none', nothing downloaded")
    p.add_argument("--epochs", type=int)
    p.set_defaults(func=cmd_quickcheck)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
