from pydantic import BaseModel

class Predict(BaseModel):
    Transaction : list
    Identity : list