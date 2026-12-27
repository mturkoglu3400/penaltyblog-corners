"""
Walk-forward test of the corner models on past matches.

Every prediction uses only matches played before it: team strengths are refitted
weekly and the weights of the signals are relearned every 13 weeks. Compared on
the same matches:

    average   league average, ignoring the teams
    basic     CornersModel (corner history only)
    no_odds   StackedCornersModel without odds
    odds      StackedCornersModel with pre-match odds

    python scripts/backtest_corners.py
    python scripts/backtest_corners.py --competition "ENG Premier League" --seasons 18
"""

import argparse
import os
import re
from pathlib import Path

from train_corners import build_model, load_corners, recent_seasons  # isort: skip

import numpy as np
import pandas as pd

from penaltyblog.models import CornerProbabilityGrid, CornersModel

VARIANTS = ["average", "basic", "no_odds", "odds"]
MIN_HISTORY = 300
# Typical fitted dispersions of CornersModel
BASIC_DISPERSION = (0.01, 0.065)


def basic_grids(rows):
    """Grids of the plain CornersModel, rebuilt from its strengths in `rows`."""
    home, away = np.indices((30, 30))
    total = rows["average"] * np.exp(rows["total_corners"])
    share = 1 / (1 + np.exp(-rows["split_corners"]))
    return [
        CornerProbabilityGrid(
            np.exp(CornersModel._log_pmf(home, away, lh, la, *BASIC_DISPERSION)), lh, la
        )
        for lh, la in zip(total * share, total * (1 - share))
    ]


def backtest(model, line, workers):
    history = model.build_history(workers).dropna(subset=["split_odds"])
    first = history["date"].iloc[MIN_HISTORY]
    parts = []
    for start in pd.date_range(first, history["date"].max(), freq="91D"):
        past = history[history["date"] < start]
        end = start + pd.Timedelta(days=91)
        rows = history[(history["date"] >= start) & (history["date"] < end)]
        if rows.empty:
            continue
        out = rows[["date", "home", "away", "corners_home", "corners_away"]].copy()
        for name in VARIANTS:
            if name == "basic":
                grids = basic_grids(rows)
            else:
                params = model._fit_combiner(past, name)
                grids = model._grids(params, rows, name)
            out[f"{name}_pred_home"] = [g.home_corner_expectation for g in grids]
            out[f"{name}_pred_away"] = [g.away_corner_expectation for g in grids]
            out[f"{name}_p_home"] = [g.home_win for g in grids]
            out[f"{name}_p_equal"] = [g.draw for g in grids]
            out[f"{name}_p_away"] = [g.away_win for g in grids]
            out[f"{name}_p_over"] = [g.total_corners("over", line) for g in grids]
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def scores(res, name, line):
    """Per-match hits (1 / 0) and log losses of one variant."""
    diff = res["corners_home"] - res["corners_away"]
    over = res["corners_home"] + res["corners_away"] > line
    home, away = res[f"{name}_p_home"], res[f"{name}_p_away"]
    p_most = np.select([diff > 0, diff == 0], [home, res[f"{name}_p_equal"]], away)
    p_over = res[f"{name}_p_over"]
    return pd.DataFrame(
        {
            # Matches with equal corners have no right answer and are left out
            "most_hit": ((home > away) == (diff > 0)).astype(float).where(diff != 0),
            "most_loss": -np.log(p_most),
            "ou_hit": ((p_over > 0.5) == over).astype(float),
            "ou_loss": -np.log(np.where(over, p_over, 1 - p_over)),
        }
    )


def report(res, line):
    per_match = {name: scores(res, name, line) for name in VARIANTS}
    print(pd.DataFrame({k: v.mean() for k, v in per_match.items()}).T.round(4))

    rng = np.random.default_rng(0)
    print("\nImprovement of each stacked model over `basic`, 95% interval")
    for name in ("no_odds", "odds"):
        for metric in ("most_hit", "most_loss", "ou_hit", "ou_loss"):
            gain = (per_match[name][metric] - per_match["basic"][metric]).dropna()
            gain = gain.to_numpy() * (1 if metric.endswith("hit") else -1)
            picks = rng.integers(0, len(gain), (2000, len(gain)))
            low, high = np.quantile(gain[picks].mean(axis=1), [0.025, 0.975])
            print(f"{name:8} {metric:10} {gain.mean():+.4f}  [{low:+.4f}, {high:+.4f}]")

    over = res["corners_home"] + res["corners_away"] > line
    print(f"\nOver {line}: predicted probability vs how often it happened")
    for name in ("basic", "odds"):
        p = res[f"{name}_p_over"]
        table = pd.DataFrame({"predicted": p, "actual": over.astype(float)})
        bins = [0, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 1]
        groups = table.groupby(pd.cut(p, bins), observed=True)
        print(f"{name}\n{groups.mean().assign(n=groups.size()).round(3).to_string()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--competition", default="TUR Super Lig")
    parser.add_argument("--seasons", type=int, default=10)
    parser.add_argument("--since", help="only report matches from this date onwards")
    parser.add_argument("--line", type=float, default=9.5)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--output-dir", type=Path, default=Path("backtest_results"))
    args = parser.parse_args()

    model = build_model(load_corners(args.competition, recent_seasons(args.seasons)))
    res = backtest(model, args.line, args.workers)

    print(f"\n=== All {len(res)} matches")
    report(res, args.line)
    if args.since:
        recent = res[res["date"] >= args.since]
        print(f"\n=== {len(recent)} matches since {args.since}")
        report(recent, args.line)

    slug = re.sub(r"\W+", "_", args.competition.lower())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"corners_{slug}.csv"
    res.round(3).to_csv(path, index=False, encoding="utf-8-sig")
    print(f"\nEvery match saved to {path}")


if __name__ == "__main__":
    main()
