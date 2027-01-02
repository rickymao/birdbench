import json
from itertools import islice

import birdnet
import pandas as pd
import tqdm

from src.load_cbi import OUT_DIR

if __name__ == "__main__":
  name_to_ebird = pd.read_csv(
      "data/scientific_name_to_ebird_code.csv", index_col="scientific_name"
  )["ebird_code"]
  model = birdnet.load("acoustic", "3.0", "onnx")
  score = 0
  errors = 0
  # load clips
  with open(OUT_DIR / "labels.jsonl") as f:
     clips = [json.loads(line) for line in islice(f, 905)]

  result = model.predict([OUT_DIR / clip["file"] for clip in clips], device="GPU", default_confidence_threshold=None)
  df = result.to_dataframe()

  # get top-1 guess for each input
  top_one = df.loc[df.groupby("input")["confidence"].idxmax()].set_index("input")["species_name"]

  # loop through 905 clips
  for clip in tqdm.tqdm(clips):
    file = clip["file"]
    label = clip["label"]
    name = top_one.get(str(OUT_DIR / file)) 
    if name is None:
      raise ValueError("a sample has no output from model")
    code = name_to_ebird.get(name.split("_")[0], None)
    score += int(code == label)
    if code == None:
      errors += 1

  print(f"TOP_1={score / len(clips)}")
    
  
