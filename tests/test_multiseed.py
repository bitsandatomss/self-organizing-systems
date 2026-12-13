from pathlib import Path
import shutil
import tempfile

import pandas as pd

from pas.experiments.multiseed import (
    MultiSeedAtlasConfig,
    MultiSeedHybridConfig,
    run_multiseed_atlas,
    run_multiseed_hybrid,
)


def _temp_root():
    return Path(tempfile.mkdtemp(prefix="pas_multiseed_"))


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_multiseed_atlas_aggregates_across_seeds():
    root = _temp_root()
    try:
        rows = [
            {
                "rule": 30,
                "wolfram_class": "III",
                "seed": s,
                "one_step_accuracy": 0.7 + 0.01 * s,
                "train_accuracy": 0.75,
                "mean_error": 0.2 + 0.01 * s,
                "final_error": 0.25,
                "horizon_0p01": 20 + s,
                "horizon_0p05": 22 + s,
                "horizon_0p1": 24 + s,
                "density_mae": 0.1,
                "density_final_error": 0.12,
                "entropy_mae": 0.05,
                "damage_slope": 0.5,
                "compressibility": 0.13,
                "entropy_mean": 0.9,
                "periodic_fraction": 0.0,
                "pattern_coverage": 0.8,
            }
            for s in (0, 1)
        ] + [
            {
                "rule": 90,
                "wolfram_class": "III",
                "seed": s,
                "one_step_accuracy": 0.85,
                "train_accuracy": 0.9,
                "mean_error": 0.1,
                "final_error": 0.15,
                "horizon_0p01": 40,
                "horizon_0p05": 42,
                "horizon_0p1": 44,
                "density_mae": 0.02,
                "density_final_error": 0.03,
                "entropy_mae": 0.01,
                "damage_slope": 0.1,
                "compressibility": 0.5,
                "entropy_mean": 0.4,
                "periodic_fraction": 0.0,
                "pattern_coverage": 0.9,
            }
            for s in (0, 1)
        ]

        source = root / "atlas_source"
        for seed in (0, 1):
            _write(
                source / f"seed_{seed}" / "atlas.csv",
                [r for r in rows if r["seed"] == seed],
            )

        summary = run_multiseed_atlas(
            MultiSeedAtlasConfig(
                seeds=[0, 1],
                source_root=str(root / "atlas_source"),
                output_dir=str(root / "atlas_out"),
                run_missing=False,
            )
        )

        assert summary["n_rules"] == 2
        assert summary["n_seeds"] == 2
        assert (root / "atlas_out" / "atlas_by_rule.csv").exists()
        assert (root / "atlas_out" / "atlas_class_summary.csv").exists()
        assert (root / "atlas_out" / "seed_correlation.csv").exists()
        assert (root / "atlas_out" / "report.html").exists()

        by_rule = pd.read_csv(root / "atlas_out" / "atlas_by_rule.csv")
        assert len(by_rule) == 2
        assert (
            list(by_rule.loc[by_rule["rule"] == 30, "horizon_0p01_mean"])[0] == 20.5
        )
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_multiseed_hybrid_aggregates_across_seeds():
    root = _temp_root()
    try:
        rows = [
            {
                "policy": p,
                "seed": s,
                "mean_error": 0.1 * (i + 1) + 0.01 * s,
                "final_error": 0.1 * (i + 1),
                "max_error": 0.2 * (i + 1),
                "density_mae": 0.05,
                "density_final_error": 0.06,
                "entropy_mae": 0.02,
                "horizon_0p05": 30 + s,
                "cost_fraction": 0.25,
                "oracle_calls": 16,
                "oracle_cost_steps": 16,
                "uncertainty_mean": 0.1,
                "disagreement_mean": 0.05,
                "novelty_mean": 0.4,
            }
            for i, p in enumerate(
                ["exact", "surrogate", "periodic_observe_4", "periodic_step_4"]
            )
            for s in (0, 1)
        ]

        source = root / "hybrid_source"
        for seed in (0, 1):
            _write(
                source / f"seed_{seed}" / "policy_summary.csv",
                [r for r in rows if r["seed"] == seed],
            )

        summary = run_multiseed_hybrid(
            MultiSeedHybridConfig(
                seeds=[0, 1],
                source_root=str(source),
                output_dir=str(root / "hybrid_out"),
                run_missing=False,
            )
        )

        assert summary["n_policies"] == 4
        assert summary["n_seeds"] == 2
        assert (root / "hybrid_out" / "hybrid_by_policy.csv").exists()
        assert (root / "hybrid_out" / "report.html").exists()

        by_policy = pd.read_csv(root / "hybrid_out" / "hybrid_by_policy.csv")
        assert len(by_policy) == 4
        row = by_policy.loc[by_policy["policy"] == "surrogate"].iloc[0]
        assert abs(row["mean_error_mean"] - 0.205) < 1e-9
    finally:
        shutil.rmtree(root, ignore_errors=True)
