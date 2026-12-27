from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.special import betaln, digamma, gammaln

from penaltyblog.models.base_model import BaseGoalsModel
from penaltyblog.models.custom_types import (
    GoalInput,
    NeutralVenueInput,
    TeamInput,
    WeightInput,
)
from penaltyblog.models.football_probability_grid import (
    FootballProbabilityGrid,
)

# Lower bound for both dispersion parameters. At this value the model is
# numerically indistinguishable from its Poisson / Binomial limit.
_MIN_DISPERSION = 1e-5


@dataclass(repr=False)
class CornerProbabilityGrid(FootballProbabilityGrid):
    """
    Probability grid over exact corner counts P(home corners = i, away corners = j).

    Inherits every market from `FootballProbabilityGrid`, with corners in place
    of goals. For example, `home_win` is the probability that the home team takes
    more corners, and `asian_handicap_probs` prices corner handicaps.
    """

    @property
    def home_corner_expectation(self) -> float:
        """Expected number of home corners."""
        return self.home_goal_expectation

    @property
    def away_corner_expectation(self) -> float:
        """Expected number of away corners."""
        return self.away_goal_expectation

    def total_corners(self, over_under: str, line: float) -> float:
        """
        Probability of the match total being over / under a line (push excluded).

        Parameters
        ----------
        over_under : {'over', 'under'}
            Side of the market.
        line : float
            Total corners line, e.g. 9.5.
        """
        return self.total_goals(over_under, line)

    def team_corners(self, side: str, over_under: str, line: float) -> float:
        """
        Probability of one team's corners being over / under a line (push excluded).

        Parameters
        ----------
        side : {'home', 'away'}
            Which team's corners to consider.
        over_under : {'over', 'under'}
            Side of the market.
        line : float
            Team corners line, e.g. 4.5.
        """
        if side not in {"home", "away"}:
            raise ValueError("side must be 'home' or 'away'")
        if over_under not in {"over", "under"}:
            raise ValueError("over_under must be 'over' or 'under'")

        dist = self.grid.sum(axis=1 if side == "home" else 0)
        counts = np.arange(len(dist))
        mask = counts > line if over_under == "over" else counts < line
        return float(dist[mask].sum())

    def __repr__(self) -> str:
        return (
            "Module: Penaltyblog\n\n"
            "Class: CornerProbabilityGrid\n\n"
            f"Home Corner Expectation: {self.home_corner_expectation:.3f}\n"
            f"Away Corner Expectation: {self.away_corner_expectation:.3f}\n\n"
            f"Most Corners Home: {self.home_win:.4f}\n"
            f"Equal Corners: {self.draw:.4f}\n"
            f"Most Corners Away: {self.away_win:.4f}\n"
        )


class CornersModel(BaseGoalsModel):
    """
    Model for predicting the number of corners taken by each team in a match.

    Corner counts differ from goals in two ways: each team's count is
    overdispersed, and the two counts are negatively correlated because a team
    that dominates territory both wins corners and denies them to its opponent.
    Independent Poisson or Negative Binomial models ignore the second effect and
    so overstate the spread of the match total.

    This model works on the total and its split instead:

    - total corners ~ Negative Binomial(mean = lambda_home + lambda_away)
    - home corners | total ~ Beta-Binomial(p = lambda_home / (lambda_home + lambda_away))

    where log(lambda) = attack + defence (+ home advantage), as in the goal models.

    Methods
    -------
    fit()
        fits the model to the data. Must be called before predicting

    predict(home_team, away_team, max_corners=30)
        predicts the probability of each corner count for a given fixture

    get_params()
        provides access to the model's fitted parameters
    """

    def __init__(
        self,
        corners_home: GoalInput,
        corners_away: GoalInput,
        teams_home: TeamInput,
        teams_away: TeamInput,
        weights: WeightInput = None,
        neutral_venue: NeutralVenueInput = None,
        shrinkage: float = 0.0,
    ):
        """
        Initialises the CornersModel class.

        Parameters
        ----------
        corners_home : array_like
            The number of corners taken by the home team
        corners_away : array_like
            The number of corners taken by the away team
        teams_home : array_like
            The names of the home teams
        teams_away : array_like
            The names of the away teams
        weights : array_like, optional
            The weights of the matches, by default None
        neutral_venue : array_like, optional
            Per-match flag (0/1) marking matches played at a neutral venue. When 1,
            home advantage is excluded for that match, by default None
        shrinkage : float, optional
            Strength of the L2 penalty pulling each team's attack and defence
            towards the league average, by default 0 (plain maximum likelihood).
            Team effects are weak relative to the noise in corner counts, so some
            shrinkage usually improves out-of-sample predictions.

        Raises
        ------
        ValueError
            If any corner count is missing, or if shrinkage is negative. Data
            sources often lack corners for a few matches; drop those rows before
            creating the model.
        """
        if not (np.isfinite(shrinkage) and shrinkage >= 0):
            raise ValueError("shrinkage must be a non-negative number.")
        for corners in (corners_home, corners_away):
            if not np.isfinite(np.asarray(corners, dtype=np.double)).all():
                raise ValueError(
                    "Corner counts contain missing values. Drop those matches first."
                )

        super().__init__(
            corners_home, corners_away, teams_home, teams_away, weights, neutral_venue
        )

        self.shrinkage = float(shrinkage)
        self._params = np.concatenate(
            ([1.0] * self.n_teams, [0.5] * self.n_teams, [0.15], [0.02], [0.05])
        )

    def __repr__(self):
        lines = ["Module: Penaltyblog", "", "Model: Corners", ""]

        if not self.fitted:
            lines.append("Status: Model not fitted")
            return "\n".join(lines)

        lines.extend(
            [
                f"Number of parameters: {self.n_params}",
                f"Log Likelihood: {round(self.loglikelihood, 3)}",
                f"AIC: {round(self.aic, 3)}",
                "",
                "{0: <20} {1:<20} {2:<20}".format("Team", "Attack", "Defence"),
                "-" * 60,
            ]
        )

        for idx, team in enumerate(self.teams):
            lines.append(
                "{0: <20} {1:<20} {2:<20}".format(
                    team,
                    round(self._params[idx], 3),
                    round(self._params[idx + self.n_teams], 3),
                )
            )

        lines.extend(
            [
                "-" * 60,
                f"Home Advantage: {round(self._params[-3], 3)}",
                f"Total Dispersion: {round(self._params[-2], 3)}",
                f"Split Dispersion: {round(self._params[-1], 3)}",
            ]
        )

        return "\n".join(lines)

    def _get_param_names(self) -> list[str]:
        return (
            [f"attack_{t}" for t in self.teams]
            + [f"defence_{t}" for t in self.teams]
            + ["home_advantage", "total_dispersion", "split_dispersion"]
        )

    def _get_tail_param_indices(self) -> dict[str, int]:
        return {"home_advantage": -3, "total_dispersion": -2, "split_dispersion": -1}

    def _lambdas(self, params, home_idx, away_idx, neutral_venue):
        """Expected home and away corners for arrays of fixtures."""
        attack = params[: self.n_teams]
        defence = params[self.n_teams : 2 * self.n_teams]
        hfa = np.where(neutral_venue, 0.0, params[-3])
        return (
            np.exp(attack[home_idx] + defence[away_idx] + hfa),
            np.exp(attack[away_idx] + defence[home_idx]),
        )

    @staticmethod
    def _log_pmf(home, away, lambda_home, lambda_away, total_disp, split_disp):
        """Joint log probability of home and away corner counts."""
        r = 1.0 / total_disp
        concentration = (1.0 - split_disp) / split_disp

        total = home + away
        mu = lambda_home + lambda_away
        a = concentration * lambda_home / mu
        b = concentration * lambda_away / mu

        log_total = (
            gammaln(total + r)
            - gammaln(r)
            - gammaln(total + 1)
            - r * np.log1p(mu / r)
            + total * np.log(mu / (r + mu))
        )
        log_split = (
            gammaln(total + 1)
            - gammaln(home + 1)
            - gammaln(away + 1)
            + betaln(home + a, away + b)
            - betaln(a, b)
        )
        return log_total + log_split

    def _team_deviations(self, params):
        """Attack and defence parameters relative to the league average."""
        n = self.n_teams
        attack, defence = params[:n], params[n : 2 * n]
        return attack - attack.mean(), defence - defence.mean()

    def _penalty(self, params: np.ndarray) -> float:
        """Shrinkage penalty added to the negative log-likelihood."""
        attack, defence = self._team_deviations(params)
        return self.shrinkage * float(attack @ attack + defence @ defence)

    def _loss_function(self, params: np.ndarray) -> float:
        """Weighted negative log-likelihood plus the shrinkage penalty."""
        lambda_home, lambda_away = self._lambdas(
            params, self.home_idx, self.away_idx, self.neutral_venue
        )
        log_pmf = self._log_pmf(
            self.goals_home,
            self.goals_away,
            lambda_home,
            lambda_away,
            params[-2],
            params[-1],
        )
        return -float(np.dot(self.weights, log_pmf)) + self._penalty(params)

    @staticmethod
    def _log_pmf_gradient(home, away, lambda_home, lambda_away, total_disp, split_disp):
        """
        Derivatives of `_log_pmf` for each match, with respect to
        log(lambda_home), log(lambda_away), total_disp and split_disp.
        """
        r = 1.0 / total_disp
        concentration = (1.0 - split_disp) / split_disp

        total = home + away
        mu = lambda_home + lambda_away
        p = lambda_home / mu
        q = 1.0 - p

        # Total: derivative with respect to its mean and to r
        d_mu = total / mu - (total + r) / (r + mu)
        d_r = (
            digamma(total + r)
            - digamma(r)
            - np.log1p(mu / r)
            + 1.0
            - (total + r) / (r + mu)
        )

        # Split: derivative with respect to p and to the concentration
        psi_home = digamma(home + concentration * p) - digamma(concentration * p)
        psi_away = digamma(away + concentration * q) - digamma(concentration * q)
        d_p = concentration * (psi_home - psi_away)
        d_concentration = (
            p * psi_home
            + q * psi_away
            - digamma(total + concentration)
            + digamma(concentration)
        )

        return (
            lambda_home * d_mu + d_p * p * q,
            lambda_away * d_mu - d_p * p * q,
            -d_r * r**2,
            -d_concentration / split_disp**2,
        )

    def _gradient(self, params: np.ndarray) -> np.ndarray:
        """Analytical gradient of `_loss_function`."""
        lambda_home, lambda_away = self._lambdas(
            params, self.home_idx, self.away_idx, self.neutral_venue
        )
        d_log_home, d_log_away, d_total_disp, d_split_disp = (
            self.weights * d
            for d in self._log_pmf_gradient(
                self.goals_home,
                self.goals_away,
                lambda_home,
                lambda_away,
                params[-2],
                params[-1],
            )
        )

        n = self.n_teams
        grad = np.empty_like(params, dtype=np.double)
        grad[:n] = np.bincount(self.home_idx, d_log_home, n) + np.bincount(
            self.away_idx, d_log_away, n
        )
        grad[n : 2 * n] = np.bincount(self.away_idx, d_log_home, n) + np.bincount(
            self.home_idx, d_log_away, n
        )
        grad[-3] = d_log_home[self.neutral_venue == 0].sum()
        grad[-2] = d_total_disp.sum()
        grad[-1] = d_split_disp.sum()
        grad = -grad

        attack_dev, defence_dev = self._team_deviations(params)
        grad[:n] += 2.0 * self.shrinkage * attack_dev
        grad[n : 2 * n] += 2.0 * self.shrinkage * defence_dev
        return grad

    def fit(
        self,
        minimizer_options: Optional[dict] = None,
        use_gradient: bool = True,
    ):
        """
        Fits the corners model to the data.

        Parameters
        ----------
        minimizer_options : dict, optional
            Dictionary of options to pass to scipy.optimize.minimize (e.g., maxiter, ftol, disp). Default is None.

        use_gradient : bool, optional
            Whether to use the analytical gradient during optimization. Default is True.
        """
        n = self.n_teams
        bounds = [(-3, 3)] * n * 2 + [
            (-4, 4),
            (_MIN_DISPERSION, 5),
            (_MIN_DISPERSION, 0.9),
        ]
        constraints = [
            {
                "type": "eq",
                "fun": lambda x: x[:n].sum() - n,
                "jac": lambda x: np.r_[np.ones(n), np.zeros(n + 3)],
            }
        ]

        self._fit(
            self._loss_function,
            self._params,
            constraints,
            bounds,
            minimizer_options,
            self._gradient if use_gradient else None,
        )

        # Report the likelihood of the data itself, without the penalty
        self.loglikelihood += self._penalty(self._params)
        self.aic = -2 * self.loglikelihood + 2 * self.n_params

    def predict(
        self,
        home_team: str,
        away_team: str,
        max_corners: int = 30,
        normalize: bool = True,
        neutral_venue: bool = False,
    ) -> CornerProbabilityGrid:
        """
        Predict corner probabilities for a given fixture.

        Parameters
        ----------
        home_team : str
            Home team name.
        away_team : str
            Away team name.
        max_corners : int, default 30
            Size of the grid, covering 0 to max_corners - 1 corners per team.
        normalize : bool, default True
            Whether to normalise the probability grid.
        neutral_venue : bool, default False
            If True, home advantage is excluded from the prediction.
        """
        return super().predict(
            home_team, away_team, max_corners, normalize, neutral_venue
        )

    def predict_many(
        self,
        home_teams: TeamInput,
        away_teams: TeamInput,
        max_corners: int = 30,
        normalize: bool = True,
        neutral_venue: NeutralVenueInput = None,
    ) -> list[CornerProbabilityGrid]:
        """
        Predict corner probabilities for multiple fixtures.

        See `predict` for the parameters; `neutral_venue` is a per-fixture flag.
        """
        return super().predict_many(
            home_teams, away_teams, max_corners, normalize, neutral_venue
        )

    def _compute_probabilities(
        self,
        home_idx: int,
        away_idx: int,
        max_goals: int,
        normalize: bool = True,
        neutral_venue: bool = False,
    ) -> CornerProbabilityGrid:
        lambda_home, lambda_away = self._lambdas(
            self._params, home_idx, away_idx, neutral_venue
        )
        home, away = np.indices((max_goals, max_goals))
        grid = np.exp(
            self._log_pmf(
                home,
                away,
                lambda_home,
                lambda_away,
                self._params[-2],
                self._params[-1],
            )
        )
        return CornerProbabilityGrid(
            grid, float(lambda_home), float(lambda_away), normalize=normalize
        )
