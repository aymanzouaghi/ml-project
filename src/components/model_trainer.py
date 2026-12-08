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

from src.exception import CustomException
from src.logger import logging

from src.utils import save_object,evaluate_models

@dataclass
class modelTrainerConfig:
    trained_model_file_path=os.path.join("artifacts", "model.pkl")

class modelTrainer:
    def __init__(self):
        self.model_trainer_config=modelTrainerConfig()
        
    def initiateModelTrainer(self, train_array, test_array):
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
            params = {
                "Random Forest": {
                    "n_estimators": [8, 16, 32, 64, 128, 256]
                },
                "Decision tree": {
                    "criterion": ["squared_error", "friedman_mse", "absolute_error"]
                },
                "Gradient boosting": {
                    "learning_rate": [0.1, 0.01, 0.05, 0.001],
                    "subsample": [0.6, 0.7, 0.8, 0.9],
                    "n_estimators": [8, 16, 32, 64, 128]
                },
                "linear regression": {},
                "K-neighbors regressor": {
                    "n_neighbors": [3, 5, 7, 9, 11],
                    "weights": ["uniform", "distance"]
                },
                "XGBRegressor": {
                    "learning_rate": [0.1, 0.01, 0.05, 0.001],
                    "n_estimators": [8, 16, 32, 64, 128]
                },
                "Catboosting Regressor": {
                    "depth": [6, 8, 10],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "iterations": [30, 50, 100]
                },
                "AdaBoost Regressor": {
                    "learning_rate": [0.1, 0.01, 0.5, 0.001],
                    "n_estimators": [8, 16, 32, 64, 128]
                }
            }
            model_report:dict=evaluate_models(X_train=X_train, y_train=y_train,X_test=X_test, y_test=y_test, models=models, param=params)
            #best model score
            best_model_score = max(sorted(model_report.values()))
            #best model name  
            best_model_name =list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]
            best_model = models[best_model_name]
            if best_model_score<0.6:
                raise CustomException("no best model found")
            logging.info(f"best found lodel in both training and testing dataset")
            
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path, 
                obj=best_model
            )
            predicted=best_model.predict(X_test)
            r2_square=r2_score(y_test, predicted)
            return r2_square
        except Exception as e:
            raise CustomException(e, sys)