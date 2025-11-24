import os
import pandas as pd

def download_msmarco_small():
    os.makedirs("data/raw", exist_ok=True)

    url = "https://raw.githubusercontent.com/nyu-dl/dl4marco-bert/master/data/msmarco_passage_dev_small.tsv"
    df = pd.read_csv(url, sep="\t", names=["query_id", "query", "passage_id", "passage"], nrows=50000)

    df.to_csv("data/raw/msmarco_small.tsv", sep="\t", index=False)
    print("Downloaded MS MARCO small subset!")

if __name__ == "__main__":
    download_msmarco_small()
