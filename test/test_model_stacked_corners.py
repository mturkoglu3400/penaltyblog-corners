import numpy as np
import pandas as pd
import pytest

from penaltyblog.models import CornerProbabilityGrid, StackedCornersModel

TEAMS = [f"T{i}" for i in range(8)]


def _league(rounds=8, seed=0):
    """Fake league in which stronger teams take more shots and more corners."""
    rng = np.random.default_rng(seed)
    strength = np.linspace(0.4, -0.4, len(TEAMS))
    rows = []
    day = pd.Timestamp("2022-01-01")
    for _ in range(rounds):
        for shift in range(1, len(TEAMS)):
            for h in range(len(TEAMS)):
                a = (h + shift) % len(TEAMS)
                edge = strength[h] - strength[a] + 0.1
                rows.append(
                    (
                        day,
                        TEAMS[h],
                        TEAMS[a],
                        rng.poisson(5 * np.exp(edge / 2)),
                        rng.poisson(5 * np.exp(-edge / 2)),
                        rng.poisson(12 * np.exp(edge / 2)),
                        rng.poisson(12 * np.exp(-edge / 2)),
                        1.05 + 1.6 * np.exp(-edge),
                        1.05 + 1.6 * np.exp(edge),
                    )
                )
            day += pd.Timedelta(days=7)
    return [list(column) for column in zip(*rows)]


@pytest.fixture(scope="module")
def data():
    return _league()


@pytest.fixture(scope="module")
def model(data):
    clf = StackedCornersModel(*data, min_matches=100)
    clf.fit()
    return clf


def test_predicts_with_and_without_odds(model):
    for odds in ((), (1.4, 7.0)):
        grid = model.predict("T0", "T7", *odds)
        assert isinstance(grid, CornerProbabilityGrid)
        assert grid.grid.sum() == pytest.approx(1.0)
        assert grid.home_win > 0.6
        assert grid.home_corner_expectation > grid.away_corner_expectation


def test_shorter_home_odds_mean_more_home_corners(model):
    assert model.get_params()["odds"]["split_odds"] > 0
    favourite = model.predict("T3", "T4", 1.3, 9.0)
    underdog = model.predict("T3", "T4", 9.0, 1.3)
    assert favourite.home_win > underdog.home_win


def test_history_never_sees_the_future(data, model):
    """Changing later results must leave earlier predictions untouched."""
    cutoff = pd.Timestamp("2022-09-01")
    changed = [list(column) for column in data]
    for i, day in enumerate(changed[0]):
        if day >= cutoff:
            changed[3][i], changed[5][i] = 15, 30
    other = StackedCornersModel(*changed, min_matches=100)
    other.build_history()

    signals = ["total_corners", "split_corners", "total_shots", "split_shots"]
    before = model.history["date"] < cutoff
    assert before.sum() > 50
    pd.testing.assert_frame_equal(
        model.history.loc[before, signals], other.history.loc[before, signals]
    )
    assert not np.allclose(
        model.history.loc[~before, signals], other.history.loc[~before, signals]
    )


def test_input_order_does_not_matter(data, model):
    order = np.random.default_rng(1).permutation(len(data[0]))
    shuffled = StackedCornersModel(
        *[[column[i] for i in order] for column in data], min_matches=100
    )
    shuffled.fit()
    np.testing.assert_allclose(
        shuffled.predict("T1", "T5").grid, model.predict("T1", "T5").grid, atol=1e-4
    )


def test_without_odds(data):
    clf = StackedCornersModel(*data[:7], min_matches=100)
    clf.fit()
    assert clf.predict("T0", "T7").home_win > 0.6
    with pytest.raises(ValueError, match="without odds"):
        clf.predict("T0", "T7", 1.4, 7.0)


def test_bad_input(data, model):
    with pytest.raises(ValueError, match="both"):
        model.predict("T0", "T1", 1.5)
    with pytest.raises(ValueError, match="greater than 1"):
        model.predict("T0", "T1", 0.5, 2.0)
    with pytest.raises(ValueError, match="training data"):
        model.predict("T0", "Nobody")
    with pytest.raises(ValueError, match="not yet fitted"):
        StackedCornersModel(*data).predict("T0", "T1")
    with pytest.raises(ValueError, match="Not enough"):
        StackedCornersModel(*data, min_matches=10**6).fit()

    missing = [list(column) for column in data]
    missing[5][0] = np.nan
    with pytest.raises(ValueError, match="missing"):
        StackedCornersModel(*missing)


def test_save_load(model, tmp_path):
    path = tmp_path / "stacked.pkl"
    model.save(str(path))
    loaded = StackedCornersModel.load(str(path))
    np.testing.assert_allclose(
        loaded.predict("T0", "T1", 1.8, 4.0).grid,
        model.predict("T0", "T1", 1.8, 4.0).grid,
    )
