# bird-bench

Tests how well audio language models identify birds from short recordings.


## Setup

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
```

Create a `.env` file in the project root:

```sh
HF_TOKEN=...        # Hugging Face: higher rate limits and faster downloads
OPENAI_API_KEY=...  # needed for cbi_eval.py
```

Don't commit `.env`.

## Get the data

```sh
uv run python load_cbi.py
uv run python load_hsn.py
```

| | CBI | HSN |
|---|---|---|
| Script | `load_cbi.py` | `load_hsn.py` |
| Source | [beans_cbi](https://huggingface.co/datasets/DBD-research-group/beans_cbi), test split | [BirdSet](https://huggingface.co/datasets/DBD-research-group/BirdSet), `HSN_scape` / `test_5s` |
| Recordings | Individual birds, from xeno-canto | Soundscapes from the Sierra Nevada, California, July 2015 |
| Clips | 3,620 | 4,551 |
| Clip length | 10 s | 5 s |
| Sample rate | 44.1 kHz | 32 kHz |
| Species | 263 | 18 |
| WAV size on disk | 2.9 GB | 1.4 GB |

The Hugging Face cache takes additional space.

- **CBI** has the same test clips as the CBI part of
  [BEANS-Zero](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Zero),
  without that dataset's 50 GB download.
- **HSN** keeps only clips with exactly one labelled species. The full split has
  12,000 clips, including ones with no bird or several.

### Output

```
data/
  cbi/
    labels.jsonl
    wav/
  hsn/
    labels.jsonl
    wav/
```

Each line of `labels.jsonl` describes one clip. `file` is relative to the dataset
folder, and `label` is an eBird species code (`aldfly` is Alder Flycatcher).

```json
{"file": "wav/XC137570.wav", "label": "aldfly"}
```

HSN clips also have a location and time:

```json
{"file": "wav/HSN_027_20150710_063805_580_585.wav", "label": "rocwre", "lat": 37.0, "long": -118.5, "date": "2015-07-10", "local_time": "6:47:54"}
```

`lat` and `long` are the general study area, so they are the same for every clip.

## Ask a model

```sh
uv run python cbi_eval.py
```

This makes a paid OpenAI API call. It is an early experiment, not a full
benchmark: it sends one hard-coded recording, `data/hsn/wav/recording_001.wav`,
which the export scripts don't create. The label it prints belongs to the first
HSN clip, not to that recording. It doesn't use the CBI clips or calculate a
score yet.

## Notes for scoring

- **Uneven classes:** 46% of HSN clips are White-crowned Sparrow (`whcspa`), so
  report per-species accuracy or macro-F1 as well as overall accuracy.
- **Codes and names:** labels are eBird codes, but models usually answer with
  common names. Map one to the other before comparing.
- **Sorted clips:** CBI is ordered by species, so sample at random when testing
  a subset.
- **Possible contamination:** xeno-canto is public, so a model may have seen CBI
  recordings in training.

## Licenses

The recordings have their own licenses. CBI is CC BY-NC-SA (non-commercial), and
HSN is [CC BY 4.0](https://zenodo.org/record/7525805).
