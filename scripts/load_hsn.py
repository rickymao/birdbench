import json
from datetime import datetime
from pathlib import Path
from typing import TypedDict, cast

import dotenv
import soundfile as sf
from datasets import ClassLabel, Dataset, load_dataset
from tqdm import tqdm

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "hsn"
WAV_DIR = OUT_DIR / "wav"


class ClipRow(TypedDict):
    """The BirdSet columns we use from each test_5s row."""

    filepath: str
    ebird_code_multilabel: list[int]
    lat: float
    long: float
    local_time: str


class ClipLabel(TypedDict):
    """One line of labels.jsonl."""

    file: str  # relative to OUT_DIR
    label: str  # eBird species code, e.g. "whcspa"
    lat: float  # study area, the same for every HSN clip
    long: float
    date: str  # YYYY-MM-DD
    local_time: str  # H:MM:SS


def has_one_species(label_ids: list[int]) -> bool:
    return len(label_ids) == 1


def load_clips() -> tuple[Dataset, ClassLabel]:
    """Return the single-species 5s clips and the label id <-> code mapping."""
    # BirdSet ships as a loading script, which needs datasets<4 and
    # trust_remote_code. The revision is pinned so that script can't change.
    test_5s = cast(
        Dataset,
        load_dataset(
            "DBD-research-group/BirdSet",
            "HSN_scape",
            split="test_5s",
            trust_remote_code=True,
            revision="f1e476b0ba15749927df577f194adca1e5513297",
        ),
    )
    clips = test_5s.select_columns(list(ClipRow.__annotations__))
    species = cast(ClassLabel, clips.features["ebird_code_multilabel"].feature)
    clips = clips.filter(has_one_species, input_columns="ebird_code_multilabel")
    return clips, species


def recording_date(source: Path) -> str:
    """Get the date from a name like HSN_027_20150710_063805_580_585.ogg."""
    return datetime.strptime(source.stem.split("_")[2], "%Y%m%d").date().isoformat()


def save_wav(source: Path, wav_path: Path) -> None:
    """Convert an audio file to 16-bit WAV."""
    audio, sample_rate = sf.read(source, dtype="int16")
    # Write then rename, so a partial file never looks finished.
    tmp_path = wav_path.with_suffix(".tmp")
    sf.write(tmp_path, audio, sample_rate, format="WAV", subtype="PCM_16")
    tmp_path.replace(wav_path)


def main() -> None:
    dotenv.load_dotenv()
    clips, species = load_clips()
    WAV_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUT_DIR / "labels.jsonl", "w") as f:
        for item in tqdm(clips, desc="Saving clips", unit="clip"):
            row = cast(ClipRow, item)
            source = Path(row["filepath"])
            wav_path = WAV_DIR / f"{source.stem}.wav"

            # Skip finished clips so an interrupted run can be restarted.
            if not wav_path.exists():
                save_wav(source, wav_path)

            record: ClipLabel = {
                "file": f"wav/{wav_path.name}",
                "label": cast(str, species.int2str(row["ebird_code_multilabel"][0])),
                "lat": row["lat"],
                "long": row["long"],
                "date": recording_date(source),
                "local_time": row["local_time"],
            }
            f.write(json.dumps(record) + "\n")

    print(f"Saved {len(clips)} clips to {OUT_DIR}")


if __name__ == "__main__":
    main()
