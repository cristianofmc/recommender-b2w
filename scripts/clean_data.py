import csv
import os
import pandas as pd
import time

RAW = "data/raw/B2W-Reviews01.csv"
CLEAN = "data/processed/b2w_clean.csv"

def clean_data(force=False):
    if not force and os.path.exists(CLEAN):
        print(f"File {CLEAN} already exists, use force=True to regenerate")
        return
    
    start_time = time.time()
    print(f"Process started at {start_time}")
    print(f"Loading raw dataset {RAW}")
    df = pd.read_csv(RAW, sep=",", quotechar='"', dtype={"reviewer_id": "string", "product_id": "string"})
    raw_rows_size = len(df)

    # string to datetime
    df["submission_date"] = pd.to_datetime(df["submission_date"], errors="coerce")

    # string to numeric
    df["overall_rating"] = pd.to_numeric(df["overall_rating"], errors="coerce")

    # raf, text to binary
    if "recommend_to_a_friend" in df.columns:
        df["recommend_to_a_friend"] = (
            df["recommend_to_a_friend"]
              .astype(str).str.strip().str.lower()
              .map({"yes": 1, "no": 0})
        )

    # NaN to "", remove blank spaces
    for col in ["review_title", "review_text", "product_name", "product_brand",
                "site_category_lv1", "site_category_lv2"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    # if duplicated (user+product), consider the last review
    df = df.sort_values("submission_date")
    df = df.drop_duplicates(subset=["reviewer_id", "product_id"], keep="last")
    after_dedup = len(df)

    os.makedirs(os.path.dirname(CLEAN), exist_ok=True)
    df.to_csv(CLEAN, index=False)

    end_time = time.time()
    print(f"RAW: {raw_rows_size}")
    print(f"After dedup: {after_dedup}")
    print(f"Finished {end_time} | total time {end_time - start_time}")

clean_data()
