import os 
import sys 
from dataclasses import dataclass
from catboost import CatBoostRegressor
from sklearn.ensemble import (
    AdaBoostRegressor, 
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.exception import CostumException
from src.logger import logging

from src.utils import save_object

@dataclass
class modelTrainerConfig:
    trained_model_file_path=os.path.join("artifacts", "model.pkl")

class modelTrainer:
    def __init__(self):
        self.model_trainer_config=modelTrainerConfig()
        
    def initiateModelTrainer(self, train_array, test_array, preprocessor_path):
        try:
            logging.info("Split training and test input data")
            X_train, y_train, X_test, y_test=(
                train_array[:,:-1],
                train_array[:,-1],
                test_array[:,:-1],
                test_array[:,-1]
            )
            models={
                "Random Forest": RandomForestRegressor(),
                "Decision tree": DecisionTreeRegressor(),
                "Gradient boosting": GradientBoostingRegressor(),
                "linear regression": LinearRegression(),
                "K-neighbors regressor": KNeighborsRegressor(),
                "XGBRegressor": XGBRegressor(),
                "Catboosting Regressor": CatBoostRegressor(),
                "AdaBoost Regressor": AdaBoostRegressor(),
            }
            
            model_report:dict=evaluate_model(X_train=X_train, y_train=y_train,X_test=X_test, y_test=y_test, models=models)
            
        except:
            pas