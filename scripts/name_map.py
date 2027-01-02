import pandas as pd

if __name__ == "__main__":
    LABELS = "https://zenodo.org/records/24362980/files/BirdNET+_V3.0_Global_12K_Labels.csv"
    labels = pd.read_csv(LABELS).dropna(subset=["ebird_code"])
    labels[["scientific_name", "common_name", "ebird_code"]].to_csv(
        "data/scientific_name_to_ebird_code.csv", index=False
    )

