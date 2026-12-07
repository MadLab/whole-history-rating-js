"""Generate neutral binary WHR reference fixtures from whole-history-rating 3.7.1."""

import json
from importlib.metadata import version
import warnings

from whr import DisconnectedPlayersWarning, WHR


SCHEMA_VERSION = 1
FIT_TOLERANCE = 1e-10
MAX_ITERATIONS = 20_000
REFERENCE_COMMIT = "83ea2af052818facd8444d57c13d47f776487971"
OPTIONS = {"w2": 300.0, "initial_prior_wins": 0.5, "hessian_damping": 1.0, "pinned_draw": 0.0}


def game(left, right, day, left_wins=True):
    return {"left": left, "right": right, "day": day, "winner": left if left_wins else right}


def dense_games():
    games = []
    names = ("a", "b", "c", "d", "e", "f")
    for day in (0, 1, 2, 4, 8, 16, 24, 33, 47, 62, 80, 121):
        for i, left in enumerate(names):
            for j, right in enumerate(names[i + 1 :], i + 1):
                score = (i * 7 + j * 11 + day * 3) % 19
                games.append(game(left, right, day, score < (6 + (i+j+day//20) % 6)))
    return games


CASES = [
    {
        "name": "one-win",
        "games": [game("a", "b", 4)],
        "queries": [["a", "b"], ["b", "a"], ["a", "unseen"], ["new-1", "new-2"]],
    },
    {
        "name": "same-day",
        "games": [
            game("a", "b", 8), game("a", "b", 8), game("a", "c", 8, False),
            game("b", "c", 8), game("b", "c", 8), game("c", "a", 8, False),
        ],
        "queries": [["a", "b"], ["a", "c"], ["c", "b"], ["unseen", "c"]],
    },
    {
        "name": "sparse-reversal",
        "games": [
            game("a", "b", 0), game("a", "b", 0), game("a", "c", 0), game("b", "c", 2),
            game("a", "b", 7), game("b", "c", 17, False), game("a", "c", 17, False),
            game("b", "a", 181), game("b", "a", 182), game("c", "a", 182),
            game("c", "b", 365), game("b", "a", 366), game("c", "a", 800),
        ],
        "queries": [["a", "b"], ["b", "c"], ["a", "c"], ["unseen", "a"]],
    },
    {
        "name": "dense-timeline",
        "games": dense_games(),
        "queries": [["a", "f"], ["b", "d"], ["c", "e"], ["f", "e"], ["e", "unseen"]],
    },
    {
        "name": "disconnected",
        "games": [
            game("a", "b", 1), game("a", "b", 3), game("x", "y", 2, False),
            game("x", "y", 20), game("x", "y", 20, False),
        ],
        "queries": [["a", "x"], ["b", "y"], ["a", "b"], ["x", "y"]],
    },
]


def new_model(games):
    model = WHR(OPTIONS)
    for item in games:
        left, right, day, winner = (item[k] for k in ("left", "right", "day", "winner"))
        model.create_game(left, right, "B" if left == winner else "W", day, 0)
    return model


def summary(model, iterations):
    return {
        "iterations": iterations,
        "maxGradientNorm": float(model.max_gradient_norm()),
        "logPosterior": float(model.log_likelihood()),
    }


def run_case(case):
    model = new_model(case["games"])
    checkpoints = [summary(model, 0)]
    count = 0
    for after in (1, 5, 25):
        model.iterate(after - count)
        count = after
        checkpoints.append(summary(model, count))
    while count < MAX_ITERATIONS and model.max_gradient_norm() > FIT_TOLERANCE:
        model.iterate(25)
        count += 25
    if model.max_gradient_norm() > FIT_TOLERANCE:
        raise RuntimeError(f"{case['name']} did not converge")
    ratings = {}
    for name, player in sorted(model.players.items()):
        ratings[name] = [
            {"day": day.day, "naturalRating": float(day.r), "elo": float(day.elo),
             "variance": float(day.uncertainty)}
            for day in player.days
        ]
    probabilities = []
    for left, right in case["queries"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DisconnectedPlayersWarning)
            point = model.probability_future_match(left, right)[0]
            uncertain = model.probability_future_match(left, right, account_for_uncertainty=True)[0]
        probabilities.append({"left": left, "right": right, "point": point, "uncertaintyIntegrated": uncertain})
    if sorted(model.players) != list(ratings):
        raise RuntimeError("Prediction created a player")
    return {
        **case, "checkpoints": checkpoints, "fit": summary(model, count), "ratings": ratings,
        "probabilities": probabilities, "components": sorted(sorted(c) for c in model.connected_components()),
    }


def main():
    if version("whole-history-rating") != "3.7.1" or version("numpy") != "2.3.5":
        raise RuntimeError("Use whole-history-rating 3.7.1 and NumPy 2.3.5")
    output = {
        "schemaVersion": SCHEMA_VERSION,
        "reference": {"package": "whole-history-rating", "version": "3.7.1",
                      "commit": REFERENCE_COMMIT, "numpy": "2.3.5"},
        "options": {"w2": 300, "initialPriorWins": 0.5, "hessianDamping": 1, "pinnedDraw": 0},
        "fitTolerance": FIT_TOLERANCE,
        "uncertaintySteps": 4,
        "cases": [run_case(case) for case in CASES],
    }
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
