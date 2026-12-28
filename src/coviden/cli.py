"""The `coviden` command."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from dataclasses import fields
from pathlib import Path

from . import __version__, registry
from .config import Config, load_config

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Settings that can be changed on the command line, with their types.
FLAGS = {
    "image_dir": str, "train_split": str, "test_split": str, "run_dir": str,
    "input_size": int, "epochs": int, "batch_size": int, "learning_rate": float,
    "weights": str, "seed": int, "workers": int,
}  # fmt: skip


def _config(args: argparse.Namespace) -> Config:
    return load_config(args.config, **{k: getattr(args, k) for k in FLAGS})


def cmd_networks(args: argparse.Namespace) -> None:
    for name in registry.NETWORKS:
        print(f"{name:18s} batch size {registry.batch_size(name)}")
    for method in registry.METHODS:
        print(f"\n{method} order: {', '.join(registry.ORDER[method])}")


def cmd_results(args: argparse.Namespace) -> None:
    from . import results

    print(results.as_markdown(results.rows(results.load(args.file))))


def cmd_train(args: argparse.Namespace) -> None:
    names = [registry.check_name(n) for n in (args.networks or registry.NETWORKS)]
    from .metrics import as_text
    from .train import train_network

    cfg = _config(args)
    for name in names:
        print(as_text(f"{name}, test", train_network(name, cfg)["test"]))


def cmd_ensemble(args: argparse.Namespace) -> None:
    methods = registry.METHODS if args.method == "both" else (args.method,)
    if args.networks:
        names = [registry.check_name(n) for n in args.networks]
        jobs = [(m, names) for m in methods]
    else:
        jobs = [(m, registry.ensemble_members(m, size)) for m in methods for size in args.size]
    from .metrics import as_text
    from .train import Predictions, run_ensemble

    cfg = _config(args)
    predictions = Predictions(cfg)
    for method, names in jobs:
        result = run_ensemble(method, names, cfg, predictions)
        for part in ("validation", "test"):
            if part in result:
                print(as_text(f"{method} of {len(names)}, {part}", result[part]))


def cmd_demo(args: argparse.Namespace) -> None:
    from .metrics import as_text
    from .synthetic import make_dataset
    from .train import Predictions, run_ensemble, train_network

    start = time.perf_counter()
    out = Path(args.out)
    marker = out / ".coviden-demo"
    if out.exists() and any(out.iterdir()):
        if not marker.exists():
            raise ValueError(f"{out} has files in it that the demo did not make. Pick another.")
        shutil.rmtree(out)
    image_dir, train_split, test_split = make_dataset(out)
    marker.touch()
    cfg = Config(
        image_dir=str(image_dir),
        train_split=str(train_split),
        test_split=str(test_split),
        run_dir=str(out),
        input_size=128,
        weights="imagenet" if args.pretrained else None,
        epochs=args.epochs,
        batch_size=8,
        seed=0,
    )
    names = ["MobileNetV2", "MobileNet"]
    print(f"Synthetic images in {image_dir}. These are drawn shapes, not X-rays.\n")
    for name in names:
        print(as_text(f"{name}, test", train_network(name, cfg, verbose=0)["test"]) + "\n")
    predictions = Predictions(cfg)
    for method in registry.METHODS:
        result = run_ensemble(method, names, cfg, predictions)
        print(as_text(f"{method} of {len(names)}, test", result["test"]) + "\n")
    print(f"Finished in {time.perf_counter() - start:.0f}s. The numbers show that the code runs.")
    if cfg.weights is None:
        print("The networks start from random weights, so expect guesses. Try --pretrained.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="coviden", description=__doc__)
    parser.add_argument("--version", action="version", version=f"coviden {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    settings = argparse.ArgumentParser(add_help=False)
    group = settings.add_argument_group("settings", "override the 2020 values")
    group.add_argument("--config", help="a TOML file of settings, such as configs/2020.toml")
    defaults = {f.name: f.default for f in fields(Config)}
    for name, kind in FLAGS.items():
        flag = "--" + name.replace("_", "-")
        group.add_argument(flag, type=kind, help=f"default: {defaults[name]}")

    p = sub.add_parser("results", help="the 2020 results, from their confusion matrices")
    p.add_argument("--file", default="results/recorded.json")
    p.set_defaults(run=cmd_results)

    p = sub.add_parser("networks", help="the fifteen networks and the ensemble orders")
    p.set_defaults(run=cmd_networks)

    p = sub.add_parser("demo", help="run the whole pipeline on made-up images, no dataset needed")
    p.add_argument("--out", default="runs/demo")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--pretrained", action="store_true", help="download ImageNet weights (26 MB)")
    p.set_defaults(run=cmd_demo)

    p = sub.add_parser("train", parents=[settings], help="train networks and score each one")
    p.add_argument("networks", nargs="*", metavar="network", help="default: all fifteen")
    p.set_defaults(run=cmd_train)

    p = sub.add_parser("ensemble", parents=[settings], help="combine trained networks")
    p.add_argument("method", choices=[*registry.METHODS, "both"])
    which = p.add_mutually_exclusive_group()
    which.add_argument(
        "--size", type=int, nargs="+", default=[5], help="first N in the 2020 order (default: 5)"
    )
    which.add_argument("--networks", nargs="+", metavar="network")
    p.set_defaults(run=cmd_ensemble)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (FileNotFoundError, ValueError) as error:
        print(f"coviden: {error}", file=sys.stderr)
        return 2
    return 0
