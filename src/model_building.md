# Model building
# processed data, x,y,n_estimators, classifier, store model

import numpy as np
import pandas as pd
import yaml
import os
from sklearn.ensemble import RandomForestClassifier
from data_collection import load_data, read_params, split_data, save_data
import pickle

def prepare_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.date_range]:
    try:
        x = data.drop(columns=["Potability"])
        y = data["Potability"]
        return x, y
    except Exception as e:
        print(f"Error in data preparation :{e}")    

def train_model(x:pd.DataFrame, y:pd.date_range, n_estimators) -> RandomForestClassifier:
    try:
        clf = RandomForestClassifier(n_estimators)
        model = clf.fit(x,y)
        return model
    except Exception as e:
        print(f"Error in model training :{e}")    

def store_model(model : RandomForestClassifier,model_file_path:str):
    try:
        with open(model_file_path, "wb") as file:
            pickle.dump(model, file)
    except Exception as e:
        print(f"Error in storing model :{e}") 
def main():
    processed_file_data_path = "./data/processed"
    params_file_path = "params.yaml"
    model_file_path = "model.pkl"
    try:
        processed_train_data = load_data(os.path.join(processed_file_data_path, "procesed_train_data.csv"))
        params = read_params(params_file_path)
        n_estimators = params["model_building"]["n_estimators"]
        x_train, y_train = prepare_data(processed_train_data)
        # Fit train in the classifier
        model = train_model(x_train, y_train,n_estimators)
        store_model(model,model_file_path)
    except Exception as e:
        print(f"Error in model building :{e}")

if __name__ == "__main__":
    main()