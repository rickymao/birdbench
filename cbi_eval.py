import base64
import json
from pathlib import Path

import dotenv
from openai import OpenAI

dotenv.load_dotenv()

DATA_DIR = Path(__file__).parent / "data" / "hsn"

# Use the first exported clip.
with open(DATA_DIR / "labels.jsonl") as f:
    clip = json.loads(f.readline())

print(clip)
audio_b64 = base64.b64encode((DATA_DIR / "wav" / "recording_001.wav").read_bytes()).decode()

client = OpenAI()
container = client.containers.create(name="python-container", memory_limit="1g")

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
                    "text": (
                        "Act as an ornithologist, this was recorded in Portland, Oregon"
                        "What bird is this?"
                    ),
                },
            ],
        }
    ],
)
print("model:", response.output_text)
print("label:", clip["label"])
