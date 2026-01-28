import os
import time
import pickle
import pandas as pd
from lightfm import LightFM
from lightfm.data import Dataset

TRAIN = "data/splits/train.csv"
OUT_DIR = "models/lightfm"

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(TRAIN, dtype={"reviewer_id":"string","product_id":"string"})

    users = df["reviewer_id"].astype(str).unique().tolist()
    items = df["product_id"].astype(str).unique().tolist()

    ds = Dataset()
    ds.fit(users=users, items=items)

    interactions, _ = ds.build_interactions(
        ( (str(u), str(i), 1.0) for u, i in zip(df["reviewer_id"], df["product_id"]) )
    )

    model = LightFM(loss="warp", no_components=64, random_state=42)

    t0 = time.time()
    model.fit(interactions, epochs=20, num_threads=8, verbose=True)
    t1 = time.time()

    with open(f"{OUT_DIR}/model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open(f"{OUT_DIR}/dataset_mapping.pkl", "wb") as f:
        pickle.dump(ds.mapping(), f)

    print("trained in seconds:", round(t1 - t0, 2))
    print("saved to:", OUT_DIR)

if __name__ == "__main__":
    main()
