import pickle
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from penaltyblog.models.corners import CornerProbabilityGrid, CornersModel
from penaltyblog.models.utils import dixon_coles_weights

# Inputs of each combiner: (match total, split between the teams)
_COMBINERS: dict[str, tuple[list[str], list[str]]] = {
    "average": ([], []),
    "no_odds": (["total_corners", "total_shots"], ["split_corners", "split_shots"]),
    "odds": (["total_corners", "total_shots"], ["split_corners", "split_odds"]),
}
_RIDGE = 2.0


def _fit_strengths(train, base_date, xi, shrinkage):
    """Team strengths for corners and for shots from one window of matches."""
    weights = dixon_coles_weights(train["date"], xi, base_date)
    fitted = {}
    for name in ("corners", "shots"):
        home, away = train[f"{name}_home"], train[f"{name}_away"]
        model = CornersModel(
            home, away, train["home"], train["away"], weights, shrinkage=shrinkage
        )
        model.fit()
        average = np.average(home + away, weights=weights)
        fitted[name] = (model, average)
    return fitted


def _features(fitted, fixtures):
    """Turn team strengths (and odds, if known) into inputs for the combiner."""
    out = fixtures.copy()
    for name, (model, average) in fitted.items():
        home_idx = np.array([model.team_to_idx[t] for t in fixtures["home"]])
        away_idx = np.array([model.team_to_idx[t] for t in fixtures["away"]])
        lambda_home, lambda_away = model._lambdas(model._params, home_idx, away_idx, 0)
        out[f"total_{name}"] = np.log((lambda_home + lambda_away) / average)
        out[f"split_{name}"] = np.log(lambda_home / lambda_away)
    out["split_odds"] = np.log(fixtures["odds_away"] / fixtures["odds_home"])
    out["average"] = fitted["corners"][1]
    return out


def _walk_forward_step(job):
    train, test, xi, shrinkage = job
    fitted = _fit_strengths(train, test["date"].min(), xi, shrinkage)
    return _features(fitted, test)


class StackedCornersModel:
    """
    Corner model combining corner history, shot history and pre-match odds.

    `CornersModel` learns only from past corners, which are a noisy measure of
    how much a team attacks. This model works in two stages:

    1. Team strengths are estimated separately from corners and from shots. For
       every past match they are estimated only from the matches before it.
    2. A regression learns how much weight each of those signals, and the match
       odds, deserve when predicting the match total and its split between the
       teams. Because it is trained on genuine past predictions, it also corrects
       overconfidence in the first stage.

    Odds are optional: one combination is learned with them and one without.

    Parameters
    ----------
    dates : array_like
        Match dates.
    teams_home, teams_away : array_like
        Team names.
    corners_home, corners_away : array_like
        Corners taken by each team.
    shots_home, shots_away : array_like
        Shots taken by each team.
    odds_home, odds_away : array_like, optional
        Pre-match decimal odds for each team to win. May contain missing values.
    xi : float, default 0.002
        Time decay per day used for the team strengths.
    shrinkage : float, default 15
        Shrinkage of the team strengths, see `CornersModel`.
    lookback_days : int, default 1100
        How far back the team strengths look.
    min_matches : int, default 250
        Matches needed before the first past prediction is made.
    """

    def __init__(
        self,
        dates,
        teams_home,
        teams_away,
        corners_home,
        corners_away,
        shots_home,
        shots_away,
        odds_home=None,
        odds_away=None,
        xi: float = 0.002,
        shrinkage: float = 15.0,
        lookback_days: int = 1100,
        min_matches: int = 250,
    ):
        if (odds_home is None) != (odds_away is None):
            raise ValueError("Provide both odds_home and odds_away, or neither.")

        n = len(dates)
        columns = {
            "date": pd.to_datetime(np.asarray(dates)),
            "home": np.asarray(teams_home, dtype=str),
            "away": np.asarray(teams_away, dtype=str),
            "corners_home": np.asarray(corners_home, dtype=float),
            "corners_away": np.asarray(corners_away, dtype=float),
            "shots_home": np.asarray(shots_home, dtype=float),
            "shots_away": np.asarray(shots_away, dtype=float),
            "odds_home": np.full(n, np.nan)
            if odds_home is None
            else np.asarray(odds_home, dtype=float),
            "odds_away": np.full(n, np.nan)
            if odds_away is None
            else np.asarray(odds_away, dtype=float),
        }
        if any(len(values) != n for values in columns.values()):
            raise ValueError("All inputs must have the same length.")

        matches = pd.DataFrame(columns)
        if matches.drop(columns=["odds_home", "odds_away"]).isna().any(axis=None):
            raise ValueError(
                "Dates, corners and shots contain missing values. "
                "Drop those matches first."
            )
        if (matches[["odds_home", "odds_away"]] <= 1).any(axis=None):
            raise ValueError("Decimal odds must be greater than 1.")

        self.matches = matches.sort_values("date", kind="stable", ignore_index=True)
        self.xi = xi
        self.shrinkage = shrinkage
        self.lookback_days = lookback_days
        self.min_matches = min_matches
        self.history: Optional[pd.DataFrame] = None
        self.combiners: dict[str, np.ndarray] = {}
        self.fitted = False

    def _window(self, before):
        dates = self.matches["date"]
        oldest = before - pd.Timedelta(days=self.lookback_days)
        return self.matches[(dates < before) & (dates >= oldest)]

    def build_history(self, n_jobs: int = 1) -> pd.DataFrame:
        """
        Weekly past predictions, each using only the matches before that week.

        Parameters
        ----------
        n_jobs : int, default 1
            Number of worker processes.
        """
        jobs = []
        for _, week in self.matches.groupby(pd.Grouper(key="date", freq="7D")):
            if week.empty:
                continue
            train = self._window(week["date"].min())
            if len(train) < self.min_matches:
                continue
            seen = set(train["home"]) | set(train["away"])
            week = week[week["home"].isin(seen) & week["away"].isin(seen)]
            if not week.empty:
                jobs.append((train, week, self.xi, self.shrinkage))
        if not jobs:
            raise ValueError("Not enough matches to build past predictions.")

        if n_jobs > 1:
            with ProcessPoolExecutor(n_jobs) as pool:
                parts = list(pool.map(_walk_forward_step, jobs, chunksize=4))
        else:
            parts = [_walk_forward_step(job) for job in jobs]
        self.history = pd.concat(parts, ignore_index=True)
        return self.history

    @staticmethod
    def _expectations(params, rows, name):
        """Mean total and home share of corners for each row."""
        total_cols, split_cols = _COMBINERS[name]
        k = len(total_cols) + 1
        total_coef, split_coef = params[:k], params[k:-2]
        mu = rows["average"].to_numpy() * np.exp(
            total_coef[0] + rows[total_cols].to_numpy(float) @ total_coef[1:]
        )
        share = expit(split_coef[0] + rows[split_cols].to_numpy(float) @ split_coef[1:])
        return mu, share

    @classmethod
    def _fit_combiner(cls, rows, name) -> np.ndarray:
        """Learn the weight of each signal from past predictions."""
        total_cols, split_cols = _COMBINERS[name]
        home = rows["corners_home"].to_numpy()
        away = rows["corners_away"].to_numpy()
        k = len(total_cols) + 1

        totals = np.column_stack([np.ones(len(rows)), rows[total_cols].to_numpy(float)])
        splits = np.column_stack([np.ones(len(rows)), rows[split_cols].to_numpy(float)])

        def loss(params):
            """Penalised negative log-likelihood and its gradient."""
            mu, share = cls._expectations(params, rows, name)
            total_disp, split_disp = np.exp(params[-2]), expit(params[-1])
            args = (home, away, mu * share, mu * (1 - share), total_disp, split_disp)
            d_home, d_away, d_total_disp, d_split_disp = CornersModel._log_pmf_gradient(
                *args
            )

            slopes = params.copy()
            slopes[[0, k, -2, -1]] = 0.0  # intercepts and dispersions are free
            value = -CornersModel._log_pmf(*args).sum() + _RIDGE * slopes @ slopes
            gradient = -np.r_[
                totals.T @ (d_home + d_away),
                splits.T @ (d_home * (1 - share) - d_away * share),
                d_total_disp.sum() * total_disp,
                d_split_disp.sum() * split_disp * (1 - split_disp),
            ]
            return value, gradient + 2 * _RIDGE * slopes

        start = np.r_[
            np.zeros(k + len(split_cols) + 1), np.log(0.015), logit(0.06)
        ]
        bounds = [(-5, 5)] * (len(start) - 2) + [(-11, 1.5), (-11, 2)]
        res = minimize(loss, start, method="L-BFGS-B", jac=True, bounds=bounds)
        if not res.success:
            raise ValueError(f"Optimization failed with message: {res.message}")
        return res.x

    @classmethod
    def _grids(cls, params, rows, name, max_corners=30, normalize=True):
        mu, share = cls._expectations(params, rows, name)
        home, away = np.indices((max_corners, max_corners))
        grids = []
        for lambda_home, lambda_away in zip(mu * share, mu * (1 - share)):
            log_pmf = CornersModel._log_pmf(
                home,
                away,
                lambda_home,
                lambda_away,
                np.exp(params[-2]),
                expit(params[-1]),
            )
            grids.append(
                CornerProbabilityGrid(
                    np.exp(log_pmf),
                    float(lambda_home),
                    float(lambda_away),
                    normalize=normalize,
                )
            )
        return grids

    def fit(self, n_jobs: int = 1):
        """
        Fit both stages.

        Parameters
        ----------
        n_jobs : int, default 1
            Number of worker processes used to rebuild the past predictions.
        """
        history = self.build_history(n_jobs)
        self.combiners = {"no_odds": self._fit_combiner(history, "no_odds")}
        with_odds = history.dropna(subset=["split_odds"])
        if len(with_odds) >= self.min_matches:
            self.combiners["odds"] = self._fit_combiner(with_odds, "odds")

        # Strengths used for future matches include everything played so far
        now = self.matches["date"].max() + pd.Timedelta(days=1)
        self._strengths = _fit_strengths(
            self._window(now), now, self.xi, self.shrinkage
        )
        self.fitted = True

    @property
    def teams(self) -> np.ndarray:
        """Teams that can be predicted."""
        self._check_fitted()
        return self._strengths["corners"][0].teams

    def _check_fitted(self):
        if not self.fitted:
            raise ValueError("Model is not yet fitted. Call `.fit()` first.")

    def predict(
        self,
        home_team: str,
        away_team: str,
        odds_home: Optional[float] = None,
        odds_away: Optional[float] = None,
        max_corners: int = 30,
        normalize: bool = True,
    ) -> CornerProbabilityGrid:
        """
        Predict corner probabilities for a fixture.

        Parameters
        ----------
        home_team, away_team : str
            Team names, as used in training.
        odds_home, odds_away : float, optional
            Pre-match decimal odds for each team to win. Improves the prediction
            of which team takes more corners.
        max_corners : int, default 30
            Size of the grid, covering 0 to max_corners - 1 corners per team.
        normalize : bool, default True
            Whether to normalise the probability grid.
        """
        self._check_fitted()
        if (odds_home is None) != (odds_away is None):
            raise ValueError("Provide both odds_home and odds_away, or neither.")
        if home_team not in self.teams or away_team not in self.teams:
            raise ValueError("Both teams must have been in the training data.")

        name = "no_odds" if odds_home is None else "odds"
        if name not in self.combiners:
            raise ValueError("The model was trained without odds.")
        if odds_home is not None and not (odds_home > 1 and odds_away > 1):
            raise ValueError("Decimal odds must be greater than 1.")

        fixture = pd.DataFrame(
            {
                "home": [home_team],
                "away": [away_team],
                "odds_home": [np.nan if odds_home is None else odds_home],
                "odds_away": [np.nan if odds_away is None else odds_away],
            }
        )
        rows = _features(self._strengths, fixture)
        return self._grids(self.combiners[name], rows, name, max_corners, normalize)[0]

    def get_params(self) -> dict[str, dict[str, float]]:
        """Learned weight of each signal, with and without odds."""
        self._check_fitted()
        out = {}
        for name, params in self.combiners.items():
            total_cols, split_cols = _COMBINERS[name]
            labels = ["total_intercept", *total_cols, "split_intercept", *split_cols]
            values = dict(zip(labels, params[:-2].tolist()))
            values["total_dispersion"] = float(np.exp(params[-2]))
            values["split_dispersion"] = float(expit(params[-1]))
            out[name] = values
        return out

    def save(self, filepath: str):
        """Save the model to disk via pickle."""
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, filepath: str) -> Any:
        """Load a model from a pickle file. Only load files you trust."""
        with open(filepath, "rb") as f:
            return pickle.load(f)
