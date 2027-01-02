"""Code shared by the CBI eval scripts."""
import datetime
import base64
import json
from itertools import islice
from pathlib import Path
from typing import TypedDict

from src.checker import Run, check_valid_output

ROOT = Path(__file__).resolve().parents[1]
CBI_DIR = ROOT / "data" / "cbi"
PROMPT_DIR = ROOT / "prompt"
PROMPT = (PROMPT_DIR / "prompt_audio_only.txt").read_text(encoding="utf-8")


class ClipRow(TypedDict):
    """One line of labels.jsonl."""

    file: str  # relative to CBI_DIR
    label: str  # eBird species code, e.g. "aldfly"


def read_clips(num_clips: int | None = None, start_idx: int = 0) -> list[ClipRow]:
    """Read num_clips lines of labels.jsonl from start_idx, or all the rest if None.

    Raises ValueError if there aren't enough.
    """
    if start_idx < 0 or (num_clips is not None and num_clips < 1):
        raise ValueError("start_idx must be nonnegative and num_clips must be positive")
    stop = None if num_clips is None else start_idx + num_clips
    with open(CBI_DIR / "labels.jsonl", encoding="utf-8") as f:
        clips: list[ClipRow] = [json.loads(line) for line in islice(f, start_idx, stop)]
    if num_clips is not None and len(clips) != num_clips:
        raise ValueError(f"Only {len(clips)} clips available from index {start_idx}")
    return clips


def audio_to_b64(clip: ClipRow) -> str:
    """Return the clip's WAV file as base64 text."""
    return base64.b64encode((CBI_DIR / clip["file"]).read_bytes()).decode()


def openai_request_body(clip: ClipRow) -> dict:
    """Return the Responses API arguments that ask OpenAI about one clip."""
    content = [
        {
            "type": "input_audio",
            "audio_url": f"data:audio/wav;base64,{audio_to_b64(clip)}",
        },
        {"type": "input_text", "text": PROMPT},
    ]
    return {
        "model": "gpt-6.3-astra",
        "reasoning": {"effort": "high"},
        "input": [{"role": "user", "content": content}],
    }


def parse_run(text: str, label: str) -> Run:
    """Turn a model's raw answer into a Run, marked as an error if it isn't valid."""
    try:
        output = json.loads(text)
    except json.JSONDecodeError:
        output = None
    if check_valid_output(output=output):
        return {"output": output, "label": label, "error": False}
    print(f"unexpected output: {text!r}")
    return {"output": output, "label": label, "error": True}

def get_date():
    """
    Get the current date and time in YY:MM:DD-HH:MM:SS
    """
    date = datetime.datetime.now()
    return f"{date:%y:%m:%d-%H:%M:%S}"