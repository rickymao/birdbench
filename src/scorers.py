import datetime
import json
from pathlib import Path
from typing import TypedDict

from .checker import Run, ValidRun, check_valid_run

SCORE_DIR = Path(__file__).parents[1] / "scores"


class BirdScore(TypedDict):
    top_1: int
    top_5: int
    count: int


def top_one_scorer(output: list[str], label: str):
    return int(output[0] == label)


def top_three_scorer(output: list[str], label: str):
    return int(label in output[:3])


def top_five_scorer(output: list[str], label: str):
    return int(label in output)

def bird_scorer(runs: list[ValidRun]) -> dict[str, BirdScore]:
    """
    Return a dict mapping a bird (eBird species name) to a top-1, top-5, and count

    Note: ignores runs that are errors 
    """
    birds: dict[str, BirdScore] = {}
    for run in runs:
        top_one_score = top_one_scorer(run["output"], run["label"])
        top_five_score = top_five_scorer(run["output"], run["label"])
        if run["label"] not in birds:
            birds[run["label"]] = {
                "top_1": 0,
                "top_5": 0,
                "count": 0
            }
        birds[run["label"]]["top_1"] += top_one_score
        birds[run["label"]]["top_5"] += top_five_score
        birds[run["label"]]["count"] += 1
    return birds

def summarize(runs: list[Run]):
    date = datetime.datetime.now()
    invalid_runs  = [run for run in runs if not check_valid_run(run=run)]
    valid_runs =  [run for run in runs if check_valid_run(run=run)]
    top_one_scores = [top_one_scorer(run["output"], run["label"]) for run in valid_runs]
    top_three_scores = [top_three_scorer(run["output"], run["label"]) for run in valid_runs]
    top_five_scores = [top_five_scorer(run["output"], run["label"]) for run in valid_runs]
    top_one_correct = sum(top_one_scores)
    top_three_correct = sum(top_three_scores)
    top_five_correct = sum(top_five_scores)
    top_one_score = top_one_correct / len(top_one_scores)
    top_three_score = top_three_correct / len(top_three_scores)
    top_five_score = top_five_correct / len(top_five_scores)
    print(f"TOP_1={top_one_score:.3f} | TOP_3={top_three_score:.3f} | TOP_5={top_five_score:.3f}")
    print(f"ERROR_COUNT={len(invalid_runs)}, ERROR_RATE={len(invalid_runs) / len(runs):.3f}")

    bird_scores = bird_scorer(valid_runs)
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    with open(SCORE_DIR / f"score-{date:%Y-%m-%d_%H-%M-%S}.json", "w") as f:
        scores = {
            "top_1": top_one_score,
            "top_3": top_three_score,
            "top_5": top_five_score,
            "birds": bird_scores
        }
        f.write(json.dumps(scores))
