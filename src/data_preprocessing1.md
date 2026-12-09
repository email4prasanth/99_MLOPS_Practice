# data preprocessing
# load raw data, fill missing value, store processed data
import numpy as np
import pandas as pd
import os
import yaml
from sklearn.model_selection import train_test_split
from data_collection import load_data, read_params, split_data, save_data

def missing_median_value(df: pd.DataFrame) -> pd.DataFrame:
    for column in df:
        if df[column].isnull().any():
            median = df[column].median()
            df.fillna({column:median}, inplace=True)
    return df

def main():
    raw_data_path = "./data/raw"
    processed_data_path = "./data/processed"
    try:
        train_raw_data = load_data(os.path.join(raw_data_path,"train_data.csv"))
        test_raw_data = load_data(os.path.join(raw_data_path,"test_data.csv"))
        processed_train_data = missing_median_value(train_raw_data)
        processed_test_data = missing_median_value(test_raw_data)
        # create processed data path
        os.makedirs(processed_data_path, exist_ok=True)
        save_data(processed_train_data, os.path.join(processed_data_path, "processed_train_data.csv"))
        save_data(processed_test_data, os.path.join(processed_data_path, "processed_test_data.csv"))
    except Exception as e:
        print(f"error in data processing : {e}")

if __name__ == "__main__":
    main()