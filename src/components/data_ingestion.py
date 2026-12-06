import os 
import sys
from src.exception import CostumException
from src.logger import logging
import pandas as pd 

from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from src.components.data_transformation import dataTransformation, dataTransformationConfig

from src.components.model_trainer import modelTrainerConfig
from src.components.model_trainer import modelTrainer
@dataclass
class dataIngestionConfig:
    train_data_path: str=os.path.join('artificts',"train.csv")
    test_data_path: str=os.path.join('artificts',"test.csv")
    raw_data_path: str=os.path.join('artificts',"data.csv")

class dataIngestion:
    def __init__(self):
        self.ingstion_config=dataIngestionConfig()
        
    def initiate_data_ingestion(self):
        logging.info("Enter the data ingestion method or component")
        try:
            df=pd.read_csv('notebook/data/stud.csv')
            logging.info('read the dataset as dataframe')
            
            os.makedirs(os.path.dirname(self.ingstion_config.train_data_path), exist_ok=True)
            
            df.to_csv(self.ingstion_config.raw_data_path,index=False, header=True)
            
            logging.info("Train Test split initiated")
            
            train_set, test_set=train_test_split(df,test_size=0.2,random_state=42)
            
            train_set.to_csv(self.ingstion_config.train_data_path,index=False, header=True)
            
            test_set.to_csv(self.ingstion_config.test_data_path,index=False, header=True)
            logging.info("Ingestion of the data is completed")
            return(
                self.ingstion_config.train_data_path,
                self.ingstion_config.test_data_path,
            )
        except Exception as e:
            raise CostumException(e,sys)

if __name__=="__main__":
    obj=dataIngestion()
    train_data, test_data =obj.initiate_data_ingestion()
    
    data_transformation=dataTransformation()
    train_arr, test_arr, _ = data_transformation.initiate_data_transformation(train_data, test_data)
    modeltrainer=modelTrainer()
    print(modeltrainer.initiateModelTrainer(train_arr, test_arr))
    