import json
from itertools import islice

import birdnet
import pandas as pd
import tqdm
from birdnet.utils.local_data import get_birdnet_app_data_folder

from src.load_cbi import OUT_DIR

if __name__ == "__main__":
    name_to_ebird = pd.read_csv(
        "data/scientific_name_to_ebird_code.csv", index_col="scientific_name"
    )["ebird_code"]
    model = birdnet.load("acoustic", "3.0", "onnx")
    top_one_score = 0
    top_five_score = 0
    errors = 0

    # Build the birds-only list
    folder = get_birdnet_app_data_folder()
    label_file = next(folder.glob("acoustic-models/v3.0/labels_raw*.csv"))
    labels = pd.read_csv(label_file)
    labels = labels[labels["taxon_group"] == "Aves"]
    birds = (labels["scientific_name"] + "_" + labels["common_name"]).tolist()
    # load clips
    with open(OUT_DIR / "labels.jsonl") as f:
        clips = [json.loads(line) for line in islice(f, 905)]

    result = model.predict(
        [OUT_DIR / clip["file"] for clip in clips],
        device="GPU",
        top_k=5,
        default_confidence_threshold=None,
        custom_species_list=birds,
    )
    df = result.to_dataframe()

    # get top-1 guess for each input
    top_one = df.loc[df.groupby("input")["confidence"].idxmax()].set_index("input")[
        "species_name"
    ]

    top_five = (
        df.sort_values("confidence", ascending=False)
        .drop_duplicates(["input", "species_name"])
        .groupby("input")["species_name"]
        .agg(
            lambda s: [
                name_to_ebird.get(name.split("_")[0]) for name in list(s.head(5))
            ]
        )
    )
    # loop through 905 clips
    for clip in tqdm.tqdm(clips):
        file = clip["file"]
        label = clip["label"]
        name = top_one.get(str(OUT_DIR / file))
        top_five_guesses = top_five.get(str(OUT_DIR / file))
        if name is None or top_five_guesses is None:
            raise ValueError("a sample has no output from model")
        top_one_code = name_to_ebird.get(name.split("_")[0])
        top_one_score += int(top_one_code == label)
        top_five_score += int(label in top_five_guesses)
        if top_one_code == None:
            errors += 1

    print(f"TOP_1={top_one_score / len(clips)} | ERROR_COUNT={errors}")
    print(f"TOP_5={top_five_score / len(clips)} | ERROR_COUNT={errors}")
