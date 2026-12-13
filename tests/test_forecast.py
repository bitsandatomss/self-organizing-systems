import numpy as np
import pytest

from pas.ca.elementary import rollout
from pas.experiments.forecast import (
    ForecastConfig,
    Forecaster,
    radius,
    run_forecast,
    sample,
    features,
)
from pas.ca.metrics import trajectory_macro_features
from pas.models.macro import MacroGRU


def test_conformal_rank_and_small_bins():
    assert radius(np.arange(9) / 10, 0.1) == 0.8
    assert radius(np.zeros(8), 0.1) == 1
    assert radius(np.array([]), 0.1) == 1
    assert radius(np.arange(19) / 20, 0.1) == 0.85


@pytest.mark.parametrize(
    "options",
    [
        dict(window=1),
        dict(rules=(30, 30)),
        dict(alpha=1),
        dict(shift=0.5),
        dict(horizon=0),
        dict(rules=()),
    ],
)
def test_bad_config(options):
    with pytest.raises(ValueError):
        ForecastConfig(**options)


def test_independent_samples_and_prefix():
    c = ForecastConfig(width=27, window=3, horizon=4, train=4, tune=4)
    x, y = sample(c, 30, 0)
    assert not np.array_equal(x, sample(c, 30, 1)[0])
    np.testing.assert_array_equal(x, sample(c, 30, 0)[0])
    np.testing.assert_array_equal(y, rollout(x[:, -1], 30, 4, keep_initial=False).swapaxes(0, 1))
    np.testing.assert_allclose(
        features(x), np.stack([trajectory_macro_features(t) for t in x]), atol=1e-7
    )


def test_mixed_routing(monkeypatch):
    c = ForecastConfig(rules=(30,), width=6, window=2, horizon=3)
    engine = Forecaster(
        c, MacroGRU(horizon=3), {30: dict(winner="persist", mean=[], cut=0.5, radii=[0.1, 0.2])}
    )
    prefix = np.array([[[0] * 6, [1] * 6], [[1] * 6, [0, 1] * 3]])
    out, q, mask = engine.predict(30, prefix)
    np.testing.assert_array_equal(mask, [False, True])
    np.testing.assert_array_equal(q, [0.1, 0.2])
    np.testing.assert_array_equal(out[0], np.ones(3))
    np.testing.assert_array_equal(out[1], rollout(prefix[1, -1], 30, 3, keep_initial=False).mean(1))
    monkeypatch.setattr(
        "pas.experiments.forecast.rollout", lambda *a, **kw: pytest.fail("unexpected oracle")
    )
    assert not engine.predict(30, prefix, tolerance=1)[2].any()
    with pytest.raises(ValueError):
        engine.predict(30, prefix * 2)


def test_roundtrip_and_conservation(tmp_path):
    c = ForecastConfig(
        rules=(184,),
        width=15,
        train=12,
        tune=12,
        calibration=80,
        test=10,
        epochs=1,
        horizon=4,
        tolerance=0,
    )
    summary = run_forecast(c, tmp_path, "cpu")
    assert (summary.served_mae == 0).all()
    assert (summary.model == "persist").all()
    engine = Forecaster.load(tmp_path)
    prefix, future = sample(c, 184, 3)
    out, _, mask = engine.predict(184, prefix)
    assert not mask.any()
    np.testing.assert_array_equal(out, future.mean(2))
    assert "__DATA__" not in (tmp_path / "report.html").read_text(encoding="utf8")
