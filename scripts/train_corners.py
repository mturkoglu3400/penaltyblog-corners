"""
Download past seasons from football-data.co.uk, train a corner model and save it.

    python scripts/train_corners.py
    python scripts/train_corners.py --competition "ENG Premier League"

Predict a fixture, optionally with the home and away win odds:

    python scripts/train_corners.py --predict Galatasaray Fenerbahce
    python scripts/train_corners.py --predict Galatasaray Fenerbahce --odds 2.10 3.40
"""

import argparse
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

# One thread per worker process; must be set before numpy is imported
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd  # noqa: E402
import requests  # noqa: E402

import penaltyblog as pb  # noqa: E402

COLUMNS = ["season", "date", "team_home", "team_away", "hc", "ac", "hs", "as"]
# Pre-match (not closing) odds, in order of preference; older seasons use other names
ODDS = {
    "odds_home": ["avg_h", "bb_av_h", "b365_h"],
    "odds_away": ["avg_a", "bb_av_a", "b365_a"],
}


def recent_seasons(n: int) -> list[str]:
    """The current season and the n - 1 before it, oldest first."""
    today = date.today()
    current = today.year if today.month >= 7 else today.year - 1
    return [f"{y}-{y + 1}" for y in range(current - n + 1, current + 1)]


def load_corners(competition: str, seasons: list[str]) -> pd.DataFrame:
    def fetch(season):
        try:
            raw = pb.scrapers.FootballData(competition, season).get_fixtures()
        except requests.RequestException as error:
            print(f"WARNING: skipped {season}: {error}")
            return None
        # Older seasons of some leagues have no corner columns at all
        df = raw.reindex(columns=COLUMNS)
        for name, sources in ODDS.items():
            odds = raw.reindex(columns=sources).apply(pd.to_numeric, errors="coerce")
            df[name] = odds.where(odds > 1).bfill(axis=1).iloc[:, 0]
        return df

    with ThreadPoolExecutor(6) as pool:
        frames = [df for df in pool.map(fetch, seasons) if df is not None]
    if not frames:
        raise SystemExit("No seasons could be downloaded.")

    df = pd.concat(frames)
    clean = df.dropna(subset=["hc", "ac", "hs", "as"])
    print(
        f"{len(clean)} matches, {clean['date'].min():%Y-%m-%d} to "
        f"{clean['date'].max():%Y-%m-%d} "
        f"({len(df) - len(clean)} without corner or shot data dropped)"
    )
    return clean


def build_model(df: pd.DataFrame, **kwargs) -> pb.models.StackedCornersModel:
    return pb.models.StackedCornersModel(
        df["date"],
        df["team_home"],
        df["team_away"],
        df["hc"],
        df["ac"],
        df["hs"],
        df["as"],
        df["odds_home"],
        df["odds_away"],
        **kwargs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--competition", default="TUR Super Lig")
    parser.add_argument("--seasons", type=int, default=10)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--output-dir", type=Path, default=Path("trained_models"))
    parser.add_argument("--predict", nargs=2, metavar=("HOME", "AWAY"))
    parser.add_argument("--odds", nargs=2, type=float, metavar=("HOME", "AWAY"))
    args = parser.parse_args()
    if args.odds and not args.predict:
        parser.error("--odds needs --predict")

    model = build_model(load_corners(args.competition, recent_seasons(args.seasons)))
    model.fit(n_jobs=args.workers)
    print(pd.DataFrame(model.get_params()).round(3).to_string(na_rep="-"))

    slug = re.sub(r"\W+", "_", args.competition.lower())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"corners_{slug}.pkl"
    model.save(str(path))
    print(f"\nSaved to {path}")

    if args.predict:
        grid = model.predict(*args.predict, *(args.odds or ()))
        print(f"\n{args.predict[0]} - {args.predict[1]}\n{grid}")
        for line in (8.5, 9.5, 10.5, 11.5):
            print(f"Over {line}: {grid.total_corners('over', line):.3f}")


if __name__ == "__main__":
    main()
