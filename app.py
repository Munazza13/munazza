import pickle
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel,Field
app=FastAPI(title="iris Prediction API")
#Load trained Model
with open("iris_model.pkl","rb")as file
  model=pickle.load(file)
#Input Validation
class irisInput(BaseModel):
  sepal_length:float=Field(gt=0)
  sepal_width:float=Field(gt=0)
  petal_length:float=Field(gt=0)
  petal_width:float=Field(gt=0) 
flower_names=["Setosa","Versicolor","Virginica"]
#Prediction endpoint
@app.post("/predict")
def predict_flower(data:irisInput):
  input_data=np.array([[
    data.sepal_length,
    data.sepat_width,
    data.petal_length,
    data.petal_width]])
prediction=model.predict(input_data)[0]
probabilities=model.predict_proba(input_data([0]
return{
      "prediction":flower_names[int(prediction)],
      "class_number":int(prediction),
      "confidence":round(float(max(probabilities)),4)
}
app.get("/")
def fome():
    return{"message":"iris API is running"}
