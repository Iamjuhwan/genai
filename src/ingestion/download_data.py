"""
Download the Bitext customer support dataset and save it into data/raw/.

Run from the project root:
    python src/ingestion/download_data.py
"""
from pathlib import Path
from datasets import load_dataset

# Resolve project root regardless of where this script is called from
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def main():
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading bitext/Bitext-customer-support-llm-chatbot-training-dataset ...")
    ds = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
    df = ds["train"].to_pandas()

    out_path = RAW_DATA_DIR / "bitext_support.parquet"
    df.to_parquet(out_path, index=False)

    print(f"Saved {len(df):,} rows to: {out_path}")
    print(f"Columns: {list(df.columns)}")


if __name__ == "__main__":
    main()
