# data collection
# libraries, load data, read params, tests_size, save split raw data"

import pandas as pd
import numpy as np
import os
import yaml
from sklearn.model_selection import train_test_split

def load_data(data_file_path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(data_file_path)
    except Exception as e:
        print(f"error in loading data:{e}")

def read_params(params_file_path:str) -> dict :
    try:
        with open(params_file_path,"r") as file:
            params = yaml.safe_load(file)
        return params
    except Exception as e:
        print(f"error in reading params")

def split_data(data:pd.DataFrame, test_size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        return train_test_split(data, test_size=test_size, random_state=20)
    except Exception as e:
        print(f"Error in spliting data:{e}")

def save_data(df: pd.DataFrame, file_path:str) -> None:
    try:
        df.to_csv(file_path, index=False)
    except Exception as e:
        print(f"errror in saving raw data:{e}")

def main():
    data_file_path = r"H:\DevOps_To_MLOps\0_MLOPS\MLOps_Notes\Data_Collection\water_potability.csv"
    params_file_path = "params.yaml"
    raw_file_path = "./data/raw"
    try:
        data =  load_data(data_file_path)
        params = read_params(params_file_path)
        test_size = params["data_collection"]["test_size"]
        train_data, test_data = split_data(data, test_size)
        # create path to store raw data
        os.makedirs(raw_file_path,exist_ok=True)
        save_data(train_data, os.path.join(raw_file_path,"train_data.csv"))
        save_data(test_data, os.path.join(raw_file_path,"test_data.csv"))
    except Exception as e:
        print(f"error in data collection:{e}")

if __name__ == "__main__":
    main()
