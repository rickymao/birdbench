"""Build, submit, or score Gemini batches for CBI."""

import argparse
import json
from io import BytesIO

from dotenv import load_dotenv
from google import genai

from src.checker import Run, check_valid_output
from src.scorers import summarize
from src.utils import CBI_DIR, PROMPT, ClipRow, audio_to_b64, read_clips

BATCH_IDS = CBI_DIR / "gemini_batch_ids.txt"


def create_requests(clip: ClipRow) -> dict:
    request = {
        "key": clip["file"],
        "request": {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": "audio/wav",
                                "data": audio_to_b64(clip)
                            }
                        },
                        {
                            "text": PROMPT
                        }
                    ]
                }
            ]
        }
    }
    return request


def batch_evaluate(num_clips: int, start_idx: int, *, dry_run: bool = False) -> None:
    """Build a single in-memory Gemini batch for the selected clips."""
    clips = read_clips(num_clips, start_idx)

    buffer = BytesIO()
    for clip in clips:
        line = (json.dumps(create_requests(clip)) + "\n").encode("utf-8")
        buffer.write(line)

    print(f"Prepared {len(clips)} clips ({buffer.tell():,} bytes)")
    if dry_run:
        return

    client = genai.Client()
    buffer.seek(0)
    uploaded = client.files.upload(file=buffer, config={"mime_type": "jsonl"})
    if not uploaded.name:
        raise RuntimeError("Gemini returned no file name for the upload")
    batch = client.batches.create(model="gemini-4-neon", src=uploaded.name)
    if not batch.name:
        raise RuntimeError("Gemini returned no batch name")
    print(f"BATCH_ID={batch.name}")
    with BATCH_IDS.open("a", encoding="utf-8") as f:
        f.write(batch.name + "\n")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-clips", type=int, default=50)
    parser.add_argument("--start-idx", type=int, default=0)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Build batches without uploading")
    mode.add_argument("--submit", action="store_true", help="Submit the batch to Gemini")
    mode.add_argument(
        "--load", nargs="?", const=str(BATCH_IDS), metavar="BATCH_OR_FILE",
        help="Score a batches/... ID or a file of IDs (default: saved Gemini batches)",
    )
    args = parser.parse_args()
    load_dotenv()
    batch_evaluate(args.num_clips, args.start_idx, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

