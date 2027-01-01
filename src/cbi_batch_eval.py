import argparse
import base64
import datetime
import json
from itertools import islice
from pathlib import Path

import dotenv
import openai
import tqdm

from .checker import check_valid_output
from .load_cbi import OUT_DIR, ClipRow
from .scorers import Runs, summarize

BATCH_ENDPOINT = "/v1/responses"
PROMPT_FILE = Path(__file__).resolve().parents[1] / "prompt" / "prompt_audio_only.txt"
PROMPT = PROMPT_FILE.read_text(encoding="utf-8")
MAX_BATCH_SIZE = 151
MAX_DATASET_SIZE = 3620

def create_request(clip: ClipRow) -> str:
    """Return one Batch API JSONL record without the trailing newline."""
    wav = (OUT_DIR / clip["file"]).read_bytes()
    audio_b64 = base64.b64encode(wav).decode()
    content = [
        {"type": "input_audio", "audio_url": f"data:audio/wav;base64,{audio_b64}"},
        {"type": "input_text", "text": PROMPT},
    ]
    return json.dumps(
        {
            "custom_id": clip["file"],
            "method": "POST",
            "url": BATCH_ENDPOINT,
            "body": {
                "model": "gpt-6.3-astra",
                "reasoning": {"effort": "high"},
                "input": [{"role": "user", "content": content}],
            },
        }
    )


def batch_evaluate(num_clips: int = 10, start_idx: int = 0) -> None:
    """Submit clips in batches of at most MAX_BATCH_SIZE.

    Submits num_clips clips from labels.jsonl, skipping the first start_idx lines.
    Raises ValueError if there aren't enough.

    Each ID is appended to batch_ids.txt as soon as its batch is created. Any error
    is raised and stops the submission, leaving the earlier IDs in the file.
    """
    date = datetime.datetime.now()
    if MAX_DATASET_SIZE < start_idx + num_clips:
        raise ValueError(
            f"num_clips exceeded {MAX_DATASET_SIZE}: {num_clips} requested from index {start_idx}"
        )
    # read the clips
    with open(OUT_DIR / "labels.jsonl") as f:
        clips = [json.loads(line) for line in islice(f, start_idx, start_idx + num_clips)]

    client = openai.OpenAI()
    # Build and upload one batch at a time so only one is held in memory.
    for start in tqdm.tqdm(range(0, len(clips), MAX_BATCH_SIZE)):
        reqs = [create_request(clip=clip) for clip in clips[start : start + MAX_BATCH_SIZE]]
        file = (f"batch-{start // MAX_BATCH_SIZE}-{date:%Y-%m-%d_%H-%M-%S}.jsonl", "\n".join(reqs).encode("utf-8"))
        batch_file = client.files.create(file=file, purpose="batch")
        batch = client.batches.create(
            input_file_id=batch_file.id, endpoint=BATCH_ENDPOINT, completion_window="24h"
        )
        # Save right away so the ID isn't lost if a later batch fails.
        with open(OUT_DIR / "batch_ids.txt", "a") as f:
            f.write(batch.id + "\n")
        print(f"BATCH_ID={batch.id}")


def get_output_text(body: dict) -> str:
    """Join the text parts of a raw Responses API body."""
    return "".join(
        part["text"]
        for item in body["output"]
        if item["type"] == "message"
        for part in item["content"]
        if part["type"] == "output_text"
    )


def load_batch(batch_ids: list[str]) -> list[Runs]:
    """Download the batches' results and pair each one with its label.

    Runs from all batches are concatenated into one list. Batches without
    results yet are skipped, so the list is empty if none have any.
    """
    client = openai.OpenAI()

    # get id to label mapping
    with open(OUT_DIR / "labels.jsonl") as f:
        clips = [json.loads(line) for line in f]
        labels = {clip["file"]: clip["label"] for clip in clips}

    runs: list[Runs] = []
    for batch_id in batch_ids:
        batch = client.batches.retrieve(batch_id)
        print(f"{batch_id} status:", batch.status)
        if batch.request_counts:
            counts = batch.request_counts
            print(f"Requests: {counts.completed}/{counts.total} done, {counts.failed} failed")
        if batch.errors and batch.errors.data:
            for error in batch.errors.data:
                print("Batch error:", error.message)
        # Failed requests are written to a separate file.
        if batch.error_file_id:
            for line in client.files.content(batch.error_file_id).text.splitlines():
                print("Request error:", line)
        if not batch.output_file_id:
            continue

        # Results can come back in any order, so match them by custom_id.
        for line in client.files.content(batch.output_file_id).text.splitlines():
            result = json.loads(line)
            file = result["custom_id"]
            text = get_output_text(result["response"]["body"])
            try:
                output = json.loads(text)
            except json.JSONDecodeError:
                output = None
            if check_valid_output(output=output):
                runs.append({"output": output, "label": labels[file], "error": False})
            else:
                print(f"unexpected output: {text!r}")
                runs.append({"output": output, "label": labels[file], "error": True})
    return runs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CBI with the OpenAI Batch API.")
    parser.add_argument(
        "--load",
        type=Path,
        metavar="BATCH_IDS_TXT",
        help="load and score the batches listed in this file (one ID per line)"
    )
    parser.add_argument(
        "--num-clips", type=int, default=50, help="clips to submit (default: 50)"
    )
    parser.add_argument(
        "--start-idx",
        type=int,
        default=0,
        help="line of labels.jsonl to start from, counting from 0 (default: 0)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dotenv.load_dotenv()

    if args.load is None:
        batch_evaluate(num_clips=args.num_clips, start_idx=args.start_idx)
        return

    # split() ignores blank lines and trailing newlines
    runs = load_batch(args.load.read_text(encoding="utf-8").split())
    if runs:
        print(f"Scored {len(runs)} clips")
        summarize(runs)
    else:
        print("No results to score.")


if __name__ == "__main__":
    main()
