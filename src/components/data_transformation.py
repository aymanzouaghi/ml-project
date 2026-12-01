import sys
import os
from dataclasses import dataclass
import numpy as np
import pandas as pd 
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.exception import CostumException
from src.logger import logging
@dataclass
class dataTransformationConfig:
    
    preprocessor_obj_file_path=os.path.join('artificts', "preprocessor.pkl")
    
class dataTransformation:
    
    def __init__(self):
        self.data_transformation_config=dataTransformationConfig()
        
    def get_Data_Transformer_object(self):
        try:
            numerical_columns=["writing_score", "reading_score"]
            categorical_columns=[
                "gender",
                "race_ethnicity",
                "parental_level_of_education",
                "lunch",
                "test_preparation_course"
                ]
            
            num_pipeline=Pipeline(
                steps=[
                    ("imputer",SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]
            )
            
            cat_pipeline=Pipeline(
                steps=[
                    ("imputer",SimpleImputer(strategy="most_frequent"))
                    ("one_hot_encoder",OneHotEncoder())
                    ("scaler", StandardScaler())
                ]
            )
            logging.info(f"numerical columns : {numerical_columns}")
            logging.info(f"categorical columns : {categorical_columns}")
            
            perprocessor=ColumnTransformer(
                [
                    ("num_pipeline",num_pipeline,numerical_columns)
                    ("cat_pipeline", cat_pipeline, categorical_columns)
                ]
            )
            
            return perprocessor
        except Exception as e:
            raise CostumException(e,sys)