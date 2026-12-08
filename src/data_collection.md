# data collection
import pandas as pd
import numpy as np
import os
import yaml
from sklearn.model_selection import train_test_split

def load_data(data_file_path : str) -> pd.DataFrame:
    try: 
        return pd.read_csv(data_file_path)
    except Exception as e:
        print("f Error in loading data:{e}")

def read_params(param_file_path):
    try:
        with open(param_file_path,"r") as file:
            params = yaml.safe_load(file)
            # print(params)
            # print(params["data_collection"]["test_size"])
        return params
    except Exception as e:
        print(f"Error in reading params:{e}")

def split_data(data: pd.DataFrame, test_size: float)-> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        return train_test_split(data, test_size=test_size, random_state=22)

    except Exception as e:
        print(f"Error in spliting the data: {e}")

def save_data(df: pd.DataFrame, path: str ) -> None:
    try:
        df.to_csv(path, index=False)
    except Exception as e:
        print(f"Error in saving splited data: {e}")

# load data, read params, save the split data
# load data, read params, save data - specify the path
# split data - need test size in params file
# create data path save data test and train.
def main():
    data_file_path =  r"H:\DevOps_To_MLOps\0_MLOPS\MLOps_Notes\Data_Collection\water_potability.csv"
    param_file_path = "params.yaml"
    raw_data_path = "./data/raw"
    try: 
        data  = load_data(data_file_path)
        params = read_params(param_file_path)
        test_size = params["data_collection"]["test_size"]
        train_data, test_data = split_data(data, test_size)
        # create a data path to store train and test data
        os.makedirs(raw_data_path, exist_ok=True)
        save_data(train_data, os.path.join(raw_data_path,"train_data.csv"))
        save_data(test_data, os.path.join(raw_data_path,"test_data.csv"))
    except Exception as e:
        print(f"error in data collection process: {e}")

if __name__ == "__main__":
    main()