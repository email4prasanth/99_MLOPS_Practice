# data collection and data preprocessing
# load data, read params, save the split data, load splitted raw data, add missing values, save the processed data

import numpy as np
import pandas as pd
import os
import yaml
from sklearn.model_selection import train_test_split

def load_data(data_path:str) -> pd.DataFrame:
    try:
        return pd.read_csv(data_path)
    except Exception as e:
        print(f"Error in loading data:{e}")

def read_params(params_file_path:str) -> dict:
    try:
        with open(params_file_path) as file:
            params =  yaml.safe_load(file)
        return params
    except Exception as e:
        print(f"Error in reading params :{e}")

def split_data(df:pd.DataFrame, test_size:str)-> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        return train_test_split(df, test_size=test_size, random_state=18)
    except Exception as e:
        print(f"Error occurs at spliting data:{e}")

def save_data(df: pd.DataFrame, data_path:str) -> None:
    try:
        df.to_csv(data_path)
    except Exception as e:
        print(f"Error in saving raw data:{e}")

def missing_mean_value(df:pd.DataFrame):
    try :
        for column in df:
            if df[column].isnull().any():
                mean_value = df[column].mean()
                df.fillna({column:mean_value}, inplace=True)
        return df
    except Exception as e:
        print(f"Error in missing mean value:{e}")

def main():
    data_file_path = r"C:\Professional_Enhancment\DevOps_To_MLOps\water_potability.csv"
    params_file_path = "params.yaml"
    raw_data_path = "./data/raw"
    procesed_data_path = "./data/processed"
    try:
        data = load_data(data_file_path)
        params = read_params(params_file_path)
        test_size = params["data_collection"]["test_size"]
        train_data, test_data = split_data(data, test_size)
        # create folder for raw data
        os.makedirs(raw_data_path, exist_ok=True)
        save_data(train_data, os.path.join(raw_data_path, "train_raw_data.csv"))
        save_data(test_data, os.path.join(raw_data_path, "test_raw_data.csv"))
        train_raw_data = load_data(os.path.join(raw_data_path, "train_raw_data.csv"))
        test_raw_data = load_data(os.path.join(raw_data_path, "test_raw_data.csv"))
        train_processed_data = missing_mean_value(train_raw_data)
        test_processed_data = missing_mean_value(test_raw_data)
        # create processed data path
        os.makedirs(procesed_data_path, exist_ok=True)
        save_data(train_processed_data, os.path.join(procesed_data_path,"procesed_train_data.csv"))
        save_data(test_processed_data, os.path.join(procesed_data_path,"procesed_test_data.csv"))

    except Exception as e:
        print(f"Error in data prepartion:{e}")

if __name__ == "__main__":
    main()
