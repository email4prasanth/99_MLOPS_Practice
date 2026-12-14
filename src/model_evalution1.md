# model evaluation
from model_building import os, yaml, pd, np, load_data, read_params, split_data, save_data,pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, f1_score, precision_score
import json

def calulate_metrics(y_test: pd.date_range, y_pred:pd.date_range) -> dict:
    try:
         return {
             'accuracy' : accuracy_score(y_test, y_pred),
             "recall":    recall_score(y_test, y_pred),
             "precision": precision_score(y_test, y_pred),
             "f1":        f1_score(y_test, y_pred),
         }
    except Exception as e:
        print(f"Error in model evaluation: {e}")    

def main():
    test_processed_data = r"data\processed\processed_test_data.csv"
    x_test = pd.read_csv(test_processed_data).iloc[:,0:-1].values
    y_test = pd.read_csv(test_processed_data).iloc[:,-1].values
    y_pred = pickle.load(open("model.pkl","rb")).predict(x_test)
    metrics_path = "metrics.json"
    try:
        metrics = calulate_metrics(y_test, y_pred)
        with open(metrics_path,"w") as file:
            json.dump(metrics, file, indent= 4)
    except Exception as e:
        print(f"Error in model evaluation: {e}")

if __name__ == "__main__":
    main()