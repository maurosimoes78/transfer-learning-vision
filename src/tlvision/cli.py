"""Command-line interface: ``tlvision {train,compare,evaluate,predict,report}``."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields, replace
from pathlib import Path

from .backbones import BACKBONES
from .data import DATASETS
from .experiment import RunConfig, evaluate_checkpoint, predict, run_experiment
from .freezing import FREEZE_STRATEGIES
from .reporting import write_report
from .transforms import AUGMENTATIONS


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    """Expose every :class:`RunConfig` field as ``--option`` with its default."""
    choices = {
        "backbone": BACKBONES.names(),
        "strategy": FREEZE_STRATEGIES.names(),
        "dataset": DATASETS.names(),
        "augmentation": AUGMENTATIONS.names(),
    }
    for f in fields(RunConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            kind = {"int": int, "float": float}.get(str(f.type), str)
            parser.add_argument(flag, type=kind, default=f.default, choices=choices.get(f.name))


def _config_from(args: argparse.Namespace) -> RunConfig:
    return RunConfig(**{f.name: getattr(args, f.name) for f in fields(RunConfig)})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tlvision", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train one backbone with one freezing strategy")
    _add_run_options(train)

    compare = sub.add_parser("compare", help="train every backbone x strategy pair, then report")
    _add_run_options(compare)
    compare.add_argument("--backbones", nargs="+", default=["resnet18", "mobilenet_v3_large"])
    compare.add_argument("--strategies", nargs="+", default=["linear_probe", "partial", "full"])
    compare.add_argument("--report-dir", default="docs")
    compare.add_argument("--skip-existing", action="store_true", help="keep runs that already have metrics")

    evaluate = sub.add_parser("evaluate", help="score a checkpoint on the test split")
    _add_run_options(evaluate)
    evaluate.add_argument("checkpoint", type=Path)

    pred = sub.add_parser("predict", help="classify image files with a checkpoint")
    pred.add_argument("checkpoint", type=Path)
    pred.add_argument("images", type=Path, nargs="+")
    pred.add_argument("--top-k", type=int, default=3)
    pred.add_argument("--device", default="auto")

    report = sub.add_parser("report", help="build the results table and charts from runs")
    report.add_argument("--runs-dir", type=Path, default=Path("runs"))
    report.add_argument("--out-dir", type=Path, default=Path("docs"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        run_experiment(_config_from(args))
    elif args.command == "compare":
        base = _config_from(args)
        for backbone in args.backbones:
            for strategy in args.strategies:
                config = replace(base, backbone=backbone, strategy=strategy)
                if args.skip_existing and (config.run_dir / "metrics.json").exists():
                    print(f"[{config.run_name}] skipped: metrics already present", flush=True)
                    continue
                run_experiment(config)
        print(write_report(Path(base.output_dir), Path(args.report_dir)))
    elif args.command == "evaluate":
        metrics = evaluate_checkpoint(args.checkpoint, _config_from(args))
        print(json.dumps(metrics.__dict__, indent=2))
    elif args.command == "predict":
        print(json.dumps(predict(args.checkpoint, args.images, args.top_k, args.device), indent=2))
    elif args.command == "report":
        print(write_report(args.runs_dir, args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
