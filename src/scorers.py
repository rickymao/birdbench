import datetime
import json
from pathlib import Path
from typing import TypedDict

SCORE_DIR = Path(__file__).parents[1] / "scores"


class Runs(TypedDict):
    label: str
    output: list[str] | None
    error: bool


def top_one_scorer(output: list[str], label: str):
    return int(output[0] == label)


def top_three_scorer(output: list[str], label: str):
    return int(label in output[:3])


def top_five_scorer(output: list[str], label: str):
    return int(label in output)


def summarize(runs: list[Runs]):
    date = datetime.datetime.now()
    errors = [run for run in runs if run["output"] is None or run["error"] is True]
    top_one_scores = [top_one_scorer(run["output"], run["label"]) for run in runs if run["error"] is False and run["output"]]
    top_three_scores = [top_three_scorer(run["output"], run["label"]) for run in runs if run["error"] is False and run["output"]]
    top_five_scores = [top_five_scorer(run["output"], run["label"]) for run in runs if run["error"] is False and run["output"]]
    top_one_correct = sum(top_one_scores)
    top_three_correct = sum(top_three_scores)
    top_five_correct = sum(top_five_scores)
    top_one_score = top_one_correct / len(top_one_scores)
    top_three_score = top_three_correct / len(top_three_scores)
    top_five_score = top_five_correct / len(top_five_scores)
    print(f"TOP_1={top_one_score:.3f} | TOP_3={top_three_score:.3f} | TOP_5={top_five_score:.3f}")
    print(f"ERROR_COUNT={len(errors)}, ERROR_RATE={len(errors) / len(runs):.3f}")
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    with open(SCORE_DIR / f"score-{date:%Y-%m-%d_%H-%M-%S}.json", "w") as f:
        scores = {
            "top_1": top_one_score,
            "top_3": top_three_score,
            "top_5": top_five_score
        }
        f.write(json.dumps(scores) + "\n")
