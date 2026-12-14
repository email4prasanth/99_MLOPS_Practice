# data preprocessing
import numpy as np
import pandas as pd
import os
import yaml
from data_collection import load_data, read_params, split_data, save_data
from sklearn.model_selection import train_test_split

def missing_mean_value(data:pd.DataFrame) -> pd.DataFrame:
    try:
        for column in data:
            if data[column].isnull().any():
                mean_value = data[column].mean()
                data.fillna({column:mean_value},inplace=True)
        return data
    except Exception as e:
        print(f"Error in missing mean values :{e}")   

def main():
    raw_data_path = "./data/raw"
    process_data_path = "./data/processed"
    try:
        train_data = load_data(os.path.join(raw_data_path,"train_raw_data.csv"))
        test_data = load_data(os.path.join(raw_data_path,"test_raw_data.csv"))
        processed_train_data = missing_mean_value(train_data)
        processed_test_data = missing_mean_value(test_data)
        # create path to store processed data
        os.makedirs(process_data_path)
        save_data(processed_train_data,os.path.join(process_data_path, "processed_train_data.csv"))
        save_data(processed_test_data,os.path.join(process_data_path, "processed_test_data.csv"))
    except Exception as e:
        print(f"Error is at data preprocessing :{e}")

if __name__ == "__main__":
    main()

