"""Prepare the bilingual spreadsheet with its field names on the second row."""

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="dataset/raw_data.xlsx")
    parser.add_argument("--output", type=Path, default=Path("dataset/preprocessing.csv"))
    args = parser.parse_args()
    df = pd.read_excel(args.data_root, header=1)
    data = pd.DataFrame()
    for field in ("title", "abstract", "keyword"):
        data[field] = df[field].replace(["nan", "NaN", "NAN", ""], pd.NA).fillna(df[f"{field}_eng"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.dropna().to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
