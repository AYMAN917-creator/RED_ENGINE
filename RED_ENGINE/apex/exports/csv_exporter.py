import pandas as pd


def experiment_csv_bytes(record):
    dataframe = pd.DataFrame([record])
    return dataframe.to_csv(index=False).encode("utf-8")
