# data collection
import numpy as np
import pandas as pd
import os
import yaml
from sklearn.model_selection import train_test_split

def load_data(data_path:str) -> pd.DataFrame:
    try:
        return pd.read_csv(data_path)
    except Exception as e:
        print(f"Error is at loading data :{e}") 
def read_params(param_file_path: str) -> dict:
    try:
        with open(param_file_path) as file:
            params = yaml.safe_load(file)
            return params
    except Exception as e:
        print(f"Error is at reading params :{e}")
def split_data(data: pd.DataFrame,test_size:float) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        train, test =  train_test_split(data,test_size=test_size,random_state=20)
        return train, test
    except Exception as e:
        print(f"Error is at reading params :{e}")
def save_data(data:pd.DataFrame, path:str):
    try:
        data.to_csv(path)
    except Exception as e:
        print(f"Error is at saving data :{e}")
def main():
    data_file_path =  r"C:\Professional_Enhancment\DevOps_To_MLOps\water_potability.csv"
    param_file_path = "params.yaml"
    raw_data_path = "./data/raw"
    try :
        data = load_data(data_file_path)
        params =  read_params(param_file_path)
        test_size =  params["data_collection"]["test_size"]
        train_data, test_data = split_data(data,test_size)
        # create path to store
        os.makedirs(raw_data_path,exist_ok=True)
        save_data(train_data, os.path.join(raw_data_path,"train_raw_data.csv"))
        save_data(test_data, os.path.join(raw_data_path,"test_raw_data.csv"))
    except Exception as e:
        print(f"Error is at data collection :{e}")

if __name__ == "__main__":
    main()