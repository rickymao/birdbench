import json
from pathlib import Path
from typing import TypedDict, cast

from datasets import Audio, Dataset, load_dataset
from dotenv import load_dotenv
from tqdm import tqdm

from src.utils import CBI_DIR, ClipRow

WAV_DIR = CBI_DIR / "wav"

class AudioFile(TypedDict):
    """An undecoded audio file."""

    bytes: bytes
    path: str


class CbiRow(TypedDict):
    """The beans_cbi columns we use."""

    path: AudioFile
    label: str


def load_clips(shuffle: bool = True, seed: int | None = None) -> Dataset:
    """Return the CBI test split: the same 3,620 clips BEANS-Zero uses."""
    clips = cast(
        Dataset,
        load_dataset(
            "DBD-research-group/beans_cbi",
            # Without data_files, the train and valid splits download too.
            data_files={"test": "data/test-*.parquet"}, # only downbload the test split
            split="test",
            # The built-in check fails when train and valid are missing.
            verification_mode="no_checks",
        ),
    )
    # The audio is already stored as WAV files, so keep the original bytes.
    ret = clips.select_columns(["path", "label"]).cast_column("path", Audio(decode=False))
    if shuffle:
        ret = ret.shuffle(seed=seed)
    return ret


def main(seed: int = 42) -> None:
    load_dotenv()
    clips = load_clips(shuffle=True, seed=seed)
    WAV_DIR.mkdir(parents=True, exist_ok=True)

    with open(CBI_DIR / "labels.jsonl", "w") as f:
        for item in tqdm(clips, desc="Saving clips", unit="clip"):
            row = cast(CbiRow, item)
            name = Path(row["path"]["path"]).name
            (WAV_DIR / name).write_bytes(row["path"]["bytes"])

            record: ClipRow = {"file": f"wav/{name}", "label": row["label"]}
            f.write(json.dumps(record) + "\n")

    print(f"Saved {len(clips)} clips to {CBI_DIR}")


if __name__ == "__main__":
    main()
