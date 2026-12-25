import dill
import pandas as pd


from fastapi import FastAPI
from pydantic import BaseModel


app = FastAPI()


with open('model/model.pkl', 'rb') as f:
    model = dill.load(f) 


class Form(BaseModel): 
        session_id: str | None = None
        client_id: str | None = None
        visit_date: str | None = None
        visit_time: str | None = None
        visit_number: int | None = None 
        utm_source: str
        utm_medium: str
        utm_campaign: str
        utm_adcontent: str
        utm_keyword: str
        device_category: str
        device_os: str
        device_brand: str
        device_model: str 
        device_screen_resolution: str
        device_browser: str
        geo_country: str
        geo_city: str

class Prediction(BaseModel):
        target: float

@app.get('/status')
def status():
        return 'Финалка'

@app.get('/version')
def version():# 
    return model['metadata']

@app.post('/predict',response_model=Prediction)
def predict(form: Form):
        import pandas as pd
        df = pd.DataFrame.from_dict([form.dict()])
        mod = model['model'].predict(df)
        return {'target': mod[0]}
        
