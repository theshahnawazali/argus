from pydantic import BaseModel

class Predict(BaseModel):
    Transaction : list
    Identity : list

class EvaluationModel(BaseModel):
    model_name : str