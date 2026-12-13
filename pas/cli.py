"""Command line entry point for PAS."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .utils import set_seed


def _rules(text: str | None) -> list[int] | None:
    if text is None:
        return None
    return [int(part) for part in text.replace(",", " ").split() if part.strip()]


def _out(args: argparse.Namespace, default: str) -> str:
    return getattr(args, "output_dir", None) or default


def _atlas(args: argparse.Namespace) -> None:
    from .atlas.build import AtlasConfig, build_eca_atlas, load_atlas
    from .atlas.plots import make_atlas_figures
    from .atlas.report import build_atlas_report

    rules = _rules(args.rules)
    config = AtlasConfig(
        rules=rules,
        quick=args.quick,
        width=args.width,
        train_ics=args.train_ics,
        test_ics=args.test_ics,
        train_steps=args.train_steps,
        horizon=args.horizon,
        epochs=args.epochs,
        hidden=args.hidden,
        seed=args.seed,
        save_models=not args.no_save_models,
        device=args.device,
        output_dir=_out(args, "outputs/atlas"),
    )
    frame = build_eca_atlas(config)
    frame, records = load_atlas(config.output_dir)
    figures = make_atlas_figures(
        frame, records, config.output_dir, example_rules=(30, 90, 110, 184)
    )
    report = build_atlas_report(
        config.output_dir,
        frame,
        records,
        figures,
        config.to_dict(),
        title="A Predictability Atlas for Elementary Cellular Automata",
    )
    print(f"atlas: {len(frame)} rules -> {config.output_dir}")
    print(f"report: {report}")


def _hybrid(args: argparse.Namespace) -> None:
    from .experiments.hybrid import HybridConfig, run_hybrid_experiment

    rules = _rules(args.rules)
    holdout = _rules(getattr(args, "holdout_patterns", None))
    holdout_patterns = tuple(holdout) if holdout is not None else HybridConfig().holdout_patterns
    if args.quick:
        config = HybridConfig(
            rules=rules or (30, 90, 184),
            width=args.width or 64,
            steps=args.steps or 32,
            n_test_ics=args.test_ics or 2,
            ensemble_size=args.ensemble_size or 2,
            n_train_ics=args.train_ics or 16,
            train_steps=args.train_steps or 12,
            epochs=args.epochs or 60,
            holdout_patterns=holdout_patterns,
            seed=args.seed,
            device=args.device,
            output_dir=_out(args, "outputs/hybrid"),
        )
    else:
        config = HybridConfig(
            rules=rules or (30, 45, 90, 110, 150, 184),
            width=args.width or 96,
            steps=args.steps or 64,
            n_test_ics=args.test_ics or 4,
            ensemble_size=args.ensemble_size or 3,
            n_train_ics=args.train_ics or 24,
            train_steps=args.train_steps or 20,
            epochs=args.epochs or 120,
            holdout_patterns=holdout_patterns,
            seed=args.seed,
            device=args.device,
            output_dir=_out(args, "outputs/hybrid"),
        )
    summary = run_hybrid_experiment(config)
    print(f"hybrid: {len(config.rules)} rules -> {config.output_dir}")
    interesting = [
        row
        for row in summary["policies"]
        if row["policy"] != "exact" and row["cost_fraction"] < 0.99
    ]
    for row in interesting[:10]:
        print(
            f"  {row['policy']:<26} error={row['mean_error']:.3f} "
            f"cost={row['cost_fraction']:.2f} horizon={row['horizon_0p05']:.1f}"
        )
    print(f"report: {summary['report']}")


def _cross_rule(args: argparse.Namespace) -> None:
    from .experiments.cross_rule import CrossRuleConfig, run_cross_rule

    if args.quick:
        config = CrossRuleConfig(
            width=args.width or 48,
            train_ics=args.train_ics or 4,
            train_steps=args.train_steps or 5,
            test_ics=args.test_ics or 4,
            test_steps=args.test_steps or 5,
            horizon=args.horizon or 24,
            test_fraction=args.test_fraction,
            epochs=args.epochs or 30,
            hidden=args.hidden or 64,
            per_rule_baseline_rules=args.per_rule_baseline_rules,
            seed=args.seed,
            device=args.device,
            output_dir=_out(args, "outputs/cross_rule"),
        )
    else:
        config = CrossRuleConfig(
            width=args.width or 64,
            train_ics=args.train_ics or 8,
            train_steps=args.train_steps or 8,
            test_ics=args.test_ics or 6,
            test_steps=args.test_steps or 10,
            horizon=args.horizon or 48,
            test_fraction=args.test_fraction,
            epochs=args.epochs or 60,
            hidden=args.hidden or 96,
            per_rule_baseline_rules=args.per_rule_baseline_rules,
            seed=args.seed,
            device=args.device,
            output_dir=_out(args, "outputs/cross_rule"),
        )
    payload = run_cross_rule(config)
    summary = payload["summary"]
    print(f"cross-rule: {summary['n_train_rules']} train / {summary['n_test_rules']} held-out")
    print(
        f"  generic 1-step={summary['generic_one_step_accuracy']:.3f} "
        f"horizon@1%={summary['generic_mean_horizon_1pct']:.1f}"
    )
    print(
        f"  factorized 1-step={summary['factorized_one_step_accuracy']:.3f} "
        f"horizon@1%={summary['factorized_mean_horizon_1pct']:.1f}"
    )
    print(f"report: {payload['report']}")


def _discovery(args: argparse.Namespace) -> None:
    from .discovery.search import DiscoveryConfig, run_discovery

    if args.quick:
        config = DiscoveryConfig(
            budget=args.budget or 50,
            initial_random=args.initial_random or 16,
            batch_size=args.batch_size or 4,
            size=args.size or 32,
            steps=args.steps or 16,
            n_soups=args.n_soups or 2,
            beta=args.beta,
            seed=args.seed,
            output_dir=_out(args, "outputs/discovery"),
        )
    else:
        config = DiscoveryConfig(
            budget=args.budget or 140,
            initial_random=args.initial_random or 28,
            batch_size=args.batch_size or 8,
            size=args.size or 48,
            steps=args.steps or 24,
            n_soups=args.n_soups or 3,
            beta=args.beta,
            seed=args.seed,
            output_dir=_out(args, "outputs/discovery"),
        )
    summary = run_discovery(config)
    print(f"discovery: {config.budget} evaluations -> {config.output_dir}")
    print(
        f"  guided best={summary['guided_best']:.3f} ({summary['guided_best_rule']}) | "
        f"random best={summary['random_best']:.3f}"
    )
    print(
        f"  guided top10={summary['guided_top10_mean']:.3f} | "
        f"random top10={summary['random_top10_mean']:.3f}"
    )
    print(f"report: {summary['report']}")


def _multiseed(args: argparse.Namespace) -> None:
    from .experiments.multiseed import (
        MultiSeedAtlasConfig,
        MultiSeedHybridConfig,
        run_multiseed_atlas,
        run_multiseed_hybrid,
    )

    seeds = _rules(args.seeds) or [0, 1, 2]
    base = Path(_out(args, "outputs/multiseed"))
    if not args.skip_atlas:
        summary = run_multiseed_atlas(
            MultiSeedAtlasConfig(
                seeds=seeds,
                source_root=args.atlas_root,
                output_dir=str(base / "atlas"),
                run_missing=args.run_missing,
                device=args.device,
            )
        )
        print(
            f"multiseed atlas: {summary['n_rules']} rules / {summary['n_seeds']} seeds "
            f"-> {base / 'atlas'}"
        )
        print(f"report: {summary['report']}")
    if not args.skip_hybrid:
        summary = run_multiseed_hybrid(
            MultiSeedHybridConfig(
                seeds=seeds,
                source_root=args.hybrid_root,
                output_dir=str(base / "hybrid"),
                run_missing=args.run_missing,
                device=args.device,
            )
        )
        print(
            f"multiseed hybrid: {summary['n_policies']} policies / "
            f"{summary['n_seeds']} seeds -> {base / 'hybrid'}"
        )
        print(f"report: {summary['report']}")


def _demo(args: argparse.Namespace) -> None:
    from .ca.life import glider_state, life_rollout
    from .experiments.hybrid import HybridConfig, run_hybrid_experiment
    from .models.local import train_eca_surrogate

    set_seed(args.seed)
    glider = glider_state(16)
    moved = life_rollout(glider, "B3/S23", 4)[-1]
    print(f"Life glider cells after 4 steps: {int(moved.sum())} (expected 5)")

    import torch

    from .utils import get_device

    device = torch.device("cpu") if args.device == "cpu" else get_device()
    _, meta = train_eca_surrogate(
        30,
        n_train_ics=12,
        n_test_ics=4,
        width=64,
        train_steps=8,
        epochs=args.epochs or 80,
        seed=args.seed,
        device=device,
    )
    print(f"rule 30 one-step accuracy: {meta['one_step_accuracy']:.3f}")

    config = HybridConfig(
        rules=(30, 90, 184),
        width=48,
        steps=24,
        n_test_ics=2,
        ensemble_size=2,
        n_train_ics=12,
        train_steps=8,
        epochs=args.epochs or 80,
        seed=args.seed,
        device=args.device,
        output_dir=str(Path(_out(args, "outputs/demo")) / "hybrid"),
    )
    summary = run_hybrid_experiment(config)
    print(f"demo report: {summary['report']}")


def _transfer(args: argparse.Namespace) -> None:
    from .experiments.transfer import TransferConfig, run_transfer

    options = (
        dict(train=24, adapt=8, test=12, calibration=16, trees=16, repeats=1) if args.quick else {}
    )
    for key in (
        "seed",
        "repeats",
        "window",
        "horizon",
        "train",
        "adapt",
        "test",
        "calibration",
        "trees",
        "alpha",
    ):
        if getattr(args, key, None) is not None:
            options[key] = getattr(args, key)
    path = Path(_out(args, "outputs/transfer"))
    result = run_transfer(TransferConfig(**options), path)
    print(result.pivot(index=["size", "family"], columns="method", values="mae").round(4))
    print(path / "report.html")


def _forecast(args: argparse.Namespace) -> None:
    import torch
    from .experiments.forecast import ForecastConfig, run_forecast

    options = dict(train=48, tune=32, calibration=48, test=48, epochs=12) if args.quick else {}
    for key in (
        "seed",
        "width",
        "horizon",
        "window",
        "epochs",
        "alpha",
        "tolerance",
        "shift",
        "train",
        "tune",
        "calibration",
        "test",
    ):
        if getattr(args, key, None) is not None:
            options[key] = getattr(args, key)
    if getattr(args, "rules", None) is not None:
        options["rules"] = tuple(_rules(args.rules))
    path = Path(_out(args, "outputs/forecast"))
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(threads, 2))
        result = run_forecast(ForecastConfig(**options), path, args.device)
    finally:
        torch.set_num_threads(threads)
    print(result.groupby("domain")[["covered", "exact", "served_mae", "violation"]].mean())
    print(path / "report.html")


def _all(args: argparse.Namespace) -> None:
    base = Path(_out(args, "outputs"))
    _atlas(
        argparse.Namespace(
            rules=None,
            quick=True,
            width=64,
            train_ics=8,
            test_ics=4,
            train_steps=8,
            horizon=32,
            epochs=60,
            hidden=64,
            no_save_models=False,
            seed=args.seed,
            device=args.device,
            output_dir=str(base / "atlas"),
        )
    )
    _hybrid(
        argparse.Namespace(
            rules=None,
            quick=True,
            width=48,
            steps=24,
            test_ics=2,
            ensemble_size=2,
            train_ics=12,
            train_steps=8,
            epochs=60,
            seed=args.seed,
            device=args.device,
            output_dir=str(base / "hybrid"),
        )
    )
    _cross_rule(
        argparse.Namespace(
            quick=True,
            width=40,
            train_ics=3,
            train_steps=4,
            test_ics=3,
            test_steps=4,
            horizon=16,
            test_fraction=0.5,
            epochs=20,
            hidden=48,
            per_rule_baseline_rules=0,
            seed=args.seed,
            device=args.device,
            output_dir=str(base / "cross_rule"),
        )
    )
    _discovery(
        argparse.Namespace(
            quick=True,
            budget=40,
            initial_random=12,
            batch_size=4,
            size=28,
            steps=12,
            n_soups=2,
            beta=1.0,
            seed=args.seed,
            output_dir=str(base / "discovery"),
        )
    )
    _forecast(
        argparse.Namespace(
            quick=True, seed=args.seed, device=args.device, output_dir=str(base / "forecast")
        )
    )
    _transfer(argparse.Namespace(quick=True, seed=args.seed, output_dir=str(base / "transfer")))
    print(f"all experiments -> {base}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pas",
        description="Predictability-aware surrogates for cellular automata and self-organizing systems.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None, help="cpu, cuda, or omit for auto")
    parser.add_argument("--output-dir", default=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--seed", type=int, default=argparse.SUPPRESS)
        subparser.add_argument("--device", default=argparse.SUPPRESS)

    transfer = sub.add_parser("transfer", help="hold out entire families of collective dynamics")
    transfer.add_argument("--seed", type=int, default=argparse.SUPPRESS)
    transfer.add_argument("--output-dir", default=argparse.SUPPRESS)
    transfer.add_argument("--quick", action="store_true")
    for name in ("repeats", "window", "horizon", "train", "adapt", "test", "calibration", "trees"):
        transfer.add_argument("--" + name, type=int)
    transfer.add_argument("--alpha", type=float)
    transfer.set_defaults(func=_transfer)

    forecast = sub.add_parser("forecast", help="calibrated density forecasts with exact fallback")
    add_common(forecast)
    forecast.add_argument("--output-dir", default=argparse.SUPPRESS)
    forecast.add_argument("--quick", action="store_true")
    forecast.add_argument("--rules", help="comma/space separated ECA rules")
    for name in ("width", "window", "epochs", "train", "tune", "calibration", "test", "horizon"):
        forecast.add_argument("--" + name, type=int)
    forecast.add_argument("--shift", type=float, help="stress-test initial density")
    forecast.add_argument("--alpha", type=float, help="target path miscoverage")
    forecast.add_argument("--tolerance", type=float, help="maximum accepted density radius")
    forecast.set_defaults(func=_forecast)

    atlas = sub.add_parser("atlas", help="build the ECA predictability atlas")
    add_common(atlas)
    atlas.add_argument("--output-dir", default=argparse.SUPPRESS)
    atlas.add_argument("--quick", action="store_true")
    atlas.add_argument("--rules", default=None, help="comma/space separated rules")
    atlas.add_argument("--width", type=int, default=96)
    atlas.add_argument("--train-ics", type=int, default=16)
    atlas.add_argument("--test-ics", type=int, default=8)
    atlas.add_argument("--train-steps", type=int, default=12)
    atlas.add_argument("--horizon", type=int, default=64)
    atlas.add_argument("--epochs", type=int, default=120)
    atlas.add_argument("--hidden", type=int, default=64)
    atlas.add_argument("--no-save-models", action="store_true")
    atlas.set_defaults(func=_atlas)

    hybrid = sub.add_parser("hybrid", help="compare exact/surrogate/adaptive policies")
    add_common(hybrid)
    hybrid.add_argument("--output-dir", default=argparse.SUPPRESS)
    hybrid.add_argument("--quick", action="store_true")
    hybrid.add_argument("--rules", default=None)
    hybrid.add_argument("--width", type=int, default=None)
    hybrid.add_argument("--steps", type=int, default=None)
    hybrid.add_argument("--test-ics", type=int, default=None)
    hybrid.add_argument("--ensemble-size", type=int, default=None)
    hybrid.add_argument("--train-ics", type=int, default=None)
    hybrid.add_argument("--train-steps", type=int, default=None)
    hybrid.add_argument("--epochs", type=int, default=None)
    hybrid.add_argument(
        "--holdout-patterns",
        default=None,
        help="neighbourhood integers to withhold, e.g. '0 1 6 7'",
    )
    hybrid.set_defaults(func=_hybrid)

    cross = sub.add_parser("cross-rule", help="held-out-rule generalization")
    add_common(cross)
    cross.add_argument("--output-dir", default=argparse.SUPPRESS)
    cross.add_argument("--quick", action="store_true")
    cross.add_argument("--width", type=int, default=None)
    cross.add_argument("--train-ics", type=int, default=None)
    cross.add_argument("--train-steps", type=int, default=None)
    cross.add_argument("--test-ics", type=int, default=None)
    cross.add_argument("--test-steps", type=int, default=None)
    cross.add_argument("--horizon", type=int, default=None)
    cross.add_argument("--test-fraction", type=float, default=0.5)
    cross.add_argument("--epochs", type=int, default=None)
    cross.add_argument("--hidden", type=int, default=None)
    cross.add_argument("--per-rule-baseline-rules", type=int, default=10)
    cross.set_defaults(func=_cross_rule)

    discovery = sub.add_parser("discovery", help="surrogate-guided Life-like rule search")
    add_common(discovery)
    discovery.add_argument("--output-dir", default=argparse.SUPPRESS)
    discovery.add_argument("--quick", action="store_true")
    discovery.add_argument("--budget", type=int, default=None)
    discovery.add_argument("--initial-random", type=int, default=None)
    discovery.add_argument("--batch-size", type=int, default=None)
    discovery.add_argument("--size", type=int, default=None)
    discovery.add_argument("--steps", type=int, default=None)
    discovery.add_argument("--n-soups", type=int, default=None)
    discovery.add_argument("--beta", type=float, default=1.0)
    discovery.set_defaults(func=_discovery)

    multiseed = sub.add_parser("multiseed", help="aggregate atlas/hybrid runs across seeds")
    add_common(multiseed)
    multiseed.add_argument("--output-dir", default=argparse.SUPPRESS)
    multiseed.add_argument(
        "--seeds", default="0,1,2", help="comma/space separated seeds to aggregate"
    )
    multiseed.add_argument("--atlas-root", default="outputs/full_atlas")
    multiseed.add_argument("--hybrid-root", default="outputs/full_hybrid")
    multiseed.add_argument(
        "--run-missing",
        action="store_true",
        help="build a seed directory if its summary is absent",
    )
    multiseed.add_argument("--skip-atlas", action="store_true")
    multiseed.add_argument("--skip-hybrid", action="store_true")
    multiseed.set_defaults(func=_multiseed)

    demo = sub.add_parser("demo", help="small end-to-end smoke run")
    add_common(demo)
    demo.add_argument("--output-dir", default=argparse.SUPPRESS)
    demo.add_argument("--epochs", type=int, default=None)
    demo.set_defaults(func=_demo)

    all_parser = sub.add_parser("all", help="run quick versions of all experiments")
    add_common(all_parser)
    all_parser.add_argument("--output-dir", default=argparse.SUPPRESS)
    all_parser.set_defaults(func=_all)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
