# model building
from data_collection import pd, np, yaml, os, load_data, read_params, split_data, save_data, train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

def prepare_model_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.date_range]:
    try:
        x = data.drop(columns=["Potability"])
        y = data["Potability"]
        return x,y
    except Exception as e:
        print(f"Error is at prepraring model data :{e}")
def train_model(x : pd.DataFrame, y : pd.date_range, n_estimators : int) -> RandomForestClassifier:
    try:
        clf = RandomForestClassifier(n_estimators)
        clf.fit(x,y)
        return clf
    except Exception as e:
        print(f"Error in taining model data:{e}")

def save_model(model, model_path:str):
    if model is None:
        raise ValueError("Refusing to save a None model")
    with open(model_path,"wb") as file:
        pickle.dump(model,file)
          
def main():
    params_file_path = "params.yaml"
    model_path = "model.pkl"
    try:
         df = load_data("./data/processed/processed_train_data.csv")
         x_train, y_train = prepare_model_data(df)
        #  x_train =  procesed_train_data.iloc[:,0:-1].values
        #  y_train =  procesed_train_data.iloc[:,-1].values
         params = read_params(params_file_path)
         print("params",params)
         n_estimators = params["model_building"]["n_estimators"]
         model = train_model(x_train,y_train, n_estimators)
         save_model(model, model_path)
    except Exception as e:
            print(f"Error is at model building :{e}")
if __name__ == "__main__":
    main()