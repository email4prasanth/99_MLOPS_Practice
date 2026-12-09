# data preparation
# fetch raw data, fill the data, store the data

import numpy as np
import pandas as pd
import os
import yaml
from sklearn.model_selection import train_test_split
from data_collection import load_data, read_params, split_data, save_data

def missing_value_mean(df:pd.DataFrame) -> pd.DataFrame:
    try:
        for column in df.columns:
            if df[column].isnull().any():
                mean_value = df[column].mean()
                df.fillna({column: mean_value}, inplace=True)
        return df
    except Exception as e:
        print(f"Error in filling missing value: {e}")

def main():
    raw_data_path = "./data/raw"
    process_data_path = "./data/processed"
    try:
        train_data = load_data(os.path.join(raw_data_path,"train_data.csv"))
        test_data = load_data(os.path.join(raw_data_path, "test_data.csv"))
        train_processed_data = missing_value_mean(train_data)
        test_processed_data = missing_value_mean(test_data)
        # create processed data path
        os.makedirs(process_data_path, exist_ok=True)
        save_data(train_processed_data, os.path.join(process_data_path, "train_processed.csv"))
        save_data(test_processed_data, os.path.join(process_data_path, "test_processed.csv"))
    except Exception as e:
        print(f"Error in data processing :{e}")


if __name__ == "__main__":
    main ()