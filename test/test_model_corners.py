import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scipy.stats import nbinom

import penaltyblog as pb
from penaltyblog.models import CornerProbabilityGrid, CornersModel

ATTACK = {"A": 1.4, "B": 1.1, "C": 0.9, "D": 0.6}
HOME_ADVANTAGE = 0.2


def _simulate(rounds=150, seed=0):
    """Corners drawn from the model itself, with known team strengths."""
    rng = np.random.default_rng(seed)
    home, away, hc, ac = [], [], [], []
    for _ in range(rounds):
        for h in ATTACK:
            for a in ATTACK:
                if h == a:
                    continue
                lh = np.exp(ATTACK[h] + 0.5 + HOME_ADVANTAGE)
                la = np.exp(ATTACK[a] + 0.5)
                mu, r, conc = lh + la, 50, 15
                total = rng.negative_binomial(r, r / (r + mu))
                share = rng.beta(conc * lh / mu, conc * la / mu)
                hc.append(rng.binomial(total, share))
                ac.append(total - hc[-1])
                home.append(h)
                away.append(a)
    return hc, ac, home, away


@pytest.fixture(scope="module")
def data():
    return _simulate()


@pytest.fixture(scope="module")
def model(data):
    clf = CornersModel(*data)
    clf.fit()
    return clf


def test_recovers_known_parameters(model):
    params = model.get_params()
    for team, attack in ATTACK.items():
        assert params[f"attack_{team}"] == pytest.approx(attack, abs=0.06)
        assert params[f"defence_{team}"] == pytest.approx(0.5, abs=0.06)
    assert params["home_advantage"] == pytest.approx(HOME_ADVANTAGE, abs=0.04)
    assert params["total_dispersion"] == pytest.approx(1 / 50, abs=0.015)
    assert params["split_dispersion"] == pytest.approx(1 / 16, abs=0.015)


@pytest.mark.parametrize("shrinkage", [0.0, 15.0])
def test_gradient_matches_numerical(data, shrinkage):
    n = len(data[0])
    rng = np.random.default_rng(1)
    clf = CornersModel(
        *data,
        weights=rng.uniform(0.2, 1, n),
        neutral_venue=rng.integers(0, 2, n),
        shrinkage=shrinkage,
    )
    x = clf._params + np.r_[rng.normal(0, 0.1, 2 * clf.n_teams), 0.05, 0.03, 0.03]
    numerical = approx_fprime(x, clf._loss_function, 1e-7)
    np.testing.assert_allclose(clf._gradient(x), numerical, rtol=1e-3, atol=0.05)


def test_grid_matches_model_definition(model):
    grid = model.predict("A", "D", max_corners=60, normalize=False)
    counts = np.arange(60)
    lh, la = grid.home_corner_expectation, grid.away_corner_expectation

    assert isinstance(grid, CornerProbabilityGrid)
    assert grid.grid.sum() == pytest.approx(1.0, abs=1e-6)
    assert grid.grid.sum(axis=1) @ counts == pytest.approx(lh, rel=1e-4)
    assert grid.grid.sum(axis=0) @ counts == pytest.approx(la, rel=1e-4)

    # The match total must follow the Negative Binomial exactly
    r = 1 / model.get_params()["total_dispersion"]
    expected = nbinom.pmf(counts, r, r / (r + lh + la))
    actual = [np.trace(np.fliplr(grid.grid), offset=59 - t) for t in counts]
    np.testing.assert_allclose(actual, expected, atol=1e-9)


def test_team_corners_are_negatively_correlated(model):
    grid = model.predict("B", "C", max_corners=60)
    i, j = np.indices(grid.grid.shape)
    covariance = (grid.grid * i * j).sum() - (grid.grid * i).sum() * (
        grid.grid * j
    ).sum()
    assert covariance < 0


def test_markets(model):
    grid = model.predict("A", "D")
    assert sum(grid.home_draw_away) == pytest.approx(1.0)
    assert grid.home_win > grid.away_win
    assert grid.total_corners("over", 9.5) + grid.total_corners(
        "under", 9.5
    ) == pytest.approx(1.0)
    assert grid.team_corners("home", "over", 4.5) > grid.team_corners(
        "away", "over", 4.5
    )
    # Integer lines exclude the push
    assert grid.team_corners("home", "over", 5) + grid.team_corners(
        "home", "under", 5
    ) == pytest.approx(1.0 - grid.grid[5].sum())
    with pytest.raises(ValueError):
        grid.team_corners("neither", "over", 4.5)
    with pytest.raises(ValueError):
        grid.team_corners("home", "above", 4.5)


def test_predict_many_matches_predict(model):
    batch = model.predict_many(["A", "B"], ["C", "D"], neutral_venue=[0, 1])
    np.testing.assert_allclose(batch[0].grid, model.predict("A", "C").grid)
    np.testing.assert_allclose(
        batch[1].grid, model.predict("B", "D", neutral_venue=True).grid
    )


def test_shrinkage_pulls_teams_together(data, model):
    shrunk = CornersModel(*data, shrinkage=500)
    shrunk.fit()
    n = model.n_teams
    assert np.std(shrunk.params_array[:n]) < np.std(model.params_array[:n])
    # The reported likelihood excludes the penalty, so it cannot beat the MLE
    assert shrunk.loglikelihood <= model.loglikelihood + 1e-3
    assert shrunk.loglikelihood == pytest.approx(
        -(shrunk._loss_function(shrunk._params) - shrunk._penalty(shrunk._params))
    )


def test_all_neutral_has_no_home_advantage(data):
    clf = CornersModel(*data, neutral_venue=[1] * len(data[0]))
    clf.fit()
    assert clf.get_params()["home_advantage"] == 0.0


def test_rejects_bad_input():
    teams = (["A", "B"], ["B", "A"])
    with pytest.raises(ValueError, match="missing"):
        CornersModel([5, np.nan], [4, 3], *teams)
    with pytest.raises(ValueError, match="non-negative"):
        CornersModel([5, -1], [4, 3], *teams)
    with pytest.raises(ValueError, match="shrinkage"):
        CornersModel([5, 6], [4, 3], *teams, shrinkage=-1)


def test_unfitted(data):
    clf = CornersModel(*data)
    assert "Model not fitted" in str(clf)
    with pytest.raises(ValueError):
        clf.predict("A", "B")


def test_param_api_and_save_load(model, tmp_path):
    idx = model.param_indices()
    params = model.get_params()
    for name in ("home_advantage", "total_dispersion", "split_dispersion"):
        assert model.params_array[idx[name]] == params[name]

    path = tmp_path / "corners.pkl"
    model.save(str(path))
    loaded = CornersModel.load(str(path))
    np.testing.assert_allclose(
        loaded.predict("A", "B").grid, model.predict("A", "B").grid
    )


@pytest.mark.local
def test_fits_footballdata(fixtures):
    clf = pb.models.CornersModel(
        fixtures["hc"], fixtures["ac"], fixtures["team_home"], fixtures["team_away"]
    )
    clf.fit()
    assert clf.predict("Man City", "Norwich").home_win > 0.7
