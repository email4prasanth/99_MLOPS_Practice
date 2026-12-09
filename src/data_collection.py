# data collection
# libraries, load data, read params, save split data
# installed python 3.15.3 at C:\Users\mprasanth\AppData\Local\Programs\Python\Python315\Scripts

import pandas as pd
import os
import numpy as np
from sklearn.model_selection import train_test_split
import yaml

def load_data(data_file_path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(data_file_path)
    except Exception as e:
        print(f"Error in loading data :{e}")

def read_params(params_file_path: str) -> dict:
    try:
        with open (params_file_path) as file:
            params = yaml.safe_load(file)
        return params
    except Exception as e:
        print(f"Error in reading params : {e}")

def split_data(df: pd.DataFrame, test_size:float) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        return train_test_split(df, test_size=test_size, random_state=16)
    except Exception as e:
        print(f"Error in spliting data: {e}")

def save_data(df: pd.DataFrame, raw_data_path: str) -> None:
    try:
        df.to_csv(raw_data_path)
    except Exception as e:
        print(f"Error in saving raw data: {e}")

def main():
    data_file_path = r"C:\Professional_Enhancment\DevOps_To_MLOps\water_potability.csv"
    params_file_path = "./params.yaml"
    raw_data_file_path = "./data/raw"
    try:
        data = load_data(data_file_path)
        params = read_params(params_file_path)
        test_size = params ["model_building"]["n_estimators"]
        train_data, test_data = split_data(data, test_size)
        # create a path for raw data
        os.makedirs(raw_data_file_path, exist_ok=True)
        save_data(train_data, os.path.join(raw_data_file_path, "train_data.csv"))
        save_data(test_data, os.path.join(raw_data_file_path, "test_data.csv"))
    except Exception as e:
        print(f"Error in data collection: {e}")

if __name__ == "__main__":
    main()
