import base64
import json
from pathlib import Path
from typing import Final

import openai
import dotenv
import random
import tqdm

from .load_cbi import OUT_DIR, ClipRow

BATCH_ENDPOINT: Final = "/v1/responses"
PROMPT_FILE = Path(__file__).resolve().parents[1] / "prompt" / "prompt_audio_only.txt"
PROMPT = PROMPT_FILE.read_text(encoding="utf-8")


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


def main(num_clips: int = 10, seed: int = 42):

    random.seed(seed)
    clips = []
    # read the clips
    with open(OUT_DIR / "labels.jsonl") as f:
        clips += [json.loads(f.readline()) for _ in range(num_clips)]
    # create the batch file
    reqs = []
    with open(OUT_DIR / "openai_batch.jsonl", "w") as f:
        for clip in tqdm.tqdm(clips):
            req = create_request(clip=clip)
            reqs.append(req)
            f.write(req + "\n")

    file = ("batch.jsonl", "\n".join(reqs).encode("utf-8"))
    # upload to openai
    client = openai.OpenAI()
    # create batch run
    batch_file = client.files.create(file=file, purpose="batch")

    batch = client.batches.create(
        input_file_id=batch_file.id, endpoint=BATCH_ENDPOINT, completion_window="24h"
    )
    print("Batch ID: " + batch.id)


if __name__ == "__main__":
    dotenv.load_dotenv()
    main(num_clips=50)
