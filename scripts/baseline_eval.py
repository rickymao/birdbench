import json

import birdnet
import tqdm
import pandas as pd   
from ..src.cbi_batch_eval import OUT_DIR

if __name__ == "__main__":
  name_to_ebird = pd.read_csv(
      "data/scientific_name_to_ebird_code.csv", index_col="scientific_name"
  )["ebird_code"]
  model = birdnet.load("acoustic", "3.0", "onnx")
  score = 0
  # load clips
  with open(OUT_DIR / "labels.jsonl") as f:
     clips = [json.loads(line) for line in f]

  # loop through 905 clips
  for clip in tqdm.tqdm(clips):
    file = clip["file"]
    label = clip["label"]
    result = model.predict(OUT_DIR / file)
    detections = result.to_dataframe()
    code = None
    if not detections.empty:
        name = str(detections["species_name"].iloc[detections["confidence"].argmax()]).split("_")[0]
        code = name_to_ebird[name]
    
  
