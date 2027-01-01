import base64
import json
from pathlib import Path
from typing import TypedDict, cast

import dotenv
from openai import OpenAI
from src.load_cbi import ClipRow
import tqdm

dotenv.load_dotenv()
DATA_DIR = Path(__file__).parents[1] / "data" / "cbi"
PROMPT_DIR = Path(__file__).parents[1] / "prompt"
PROMPT_FILE = "prompt_audio_only.txt"

class Runs(TypedDict):
    label: str
    output: list[str] | None
    error: bool

def to_audio_b64(clip: ClipRow):
    return base64.b64encode((DATA_DIR / clip["file"]).read_bytes()).decode()

def data_loader():
    clips = []
    # Use the first exported clip.
    with open(DATA_DIR / "labels.jsonl") as f:
        for _ in range(10):
            clip = json.loads(f.readline())
            clip = cast(ClipRow, clip)
            clips.append(clip)
    return clips

def top_one_scorer(output: list[str], label: str):
    return int(output[0] == label)

def summarize(runs: list[Runs]):
    errors = [run for run in runs if run["output"] is None or run["error"] is True]
    scores = [top_one_scorer(run["output"], run["label"]) for run in runs if run["error"] is False and run["output"]]
    num_correct = sum(scores)
    print(f"SCORE={num_correct / len(scores):.3f}")
    print(f"ERROR_COUNT={len(errors)}, ERROR_RATE={len(errors) / len(runs):.3f}", )


def solver(clips: list[ClipRow]):

    # get prompt
    with open(PROMPT_DIR / PROMPT_FILE) as f:
        prompt = f.read()

    client = OpenAI()
    runs: list[Runs] = []
    for clip in tqdm.tqdm(clips):
        audio_b64 = to_audio_b64(clip=clip)
        response = client.responses.create(
            model="gpt-6.3-astra",
            reasoning={ "effort": "high"},
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "audio_url": f"data:audio/wav;base64,{audio_b64}",
                        },
                        {
                            "type": "input_text",
                            "text": prompt,
                        },
                    ],
                }
            ],
        )

        try:
            output = json.loads(response.output_text)
            runs.append({
                "output": output,
                "label": clip["label"],
                "error": False
            })
        except json.JSONDecodeError as e:
            print(e, clip)
        print("model:", response.output_text)
        print("label:", clip["label"])
    return runs

def main():
    clips = data_loader()
    runs = solver(clips=clips)
    summarize(runs)


if __name__ == "__main__":
    main()