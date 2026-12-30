"""Web service that predicts whether a patient will miss a medical appointment.

Run locally:  uvicorn predict:app --host 0.0.0.0 --port 9696
Docs (Swagger UI): http://localhost:9696/docs
"""
import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from features import build_features, to_records

MODEL_PATH = Path(os.getenv('MODEL_PATH', 'model.bin'))

with MODEL_PATH.open('rb') as f:
    artifact = pickle.load(f)
model = artifact['model']
THRESHOLD = artifact['threshold']

app = FastAPI(title='Medical appointment no-show predictor')


class Appointment(BaseModel):
    gender: Literal['F', 'M']
    scheduled_day: datetime = Field(description='When the appointment was booked, e.g. 2016-04-29T18:38:08Z')
    appointment_day: datetime = Field(description='Day of the appointment, e.g. 2016-05-10')
    age: int = Field(ge=0, le=110)
    neighbourhood: str = Field(description='Neighbourhood of the clinic, e.g. JARDIM CAMBURI')
    scholarship: Literal[0, 1] = Field(description='Enrolled in the Bolsa Familia welfare programme')
    hipertension: Literal[0, 1]
    diabetes: Literal[0, 1]
    alcoholism: Literal[0, 1]
    handcap: int = Field(ge=0, le=4, description='Level of handicap, 0 = none')
    sms_received: Literal[0, 1] = Field(description='Patient was sent an SMS reminder')


class Prediction(BaseModel):
    no_show_probability: float
    will_miss: bool
    threshold: float


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/predict', response_model=Prediction)
def predict(appointment: Appointment):
    row = pd.DataFrame([{
        'scheduledday': appointment.scheduled_day.isoformat(),
        'appointmentday': appointment.appointment_day.isoformat(),
        'age': appointment.age,
        'gender': appointment.gender,
        'neighbourhood': appointment.neighbourhood,
        'handcap': appointment.handcap,
        'scholarship': appointment.scholarship,
        'hipertension': appointment.hipertension,
        'diabetes': appointment.diabetes,
        'alcoholism': appointment.alcoholism,
        'sms_received': appointment.sms_received,
    }])
    features = build_features(row)
    if features.loc[0, 'days_wait'] < 0:
        raise HTTPException(status_code=422, detail='appointment_day must not be earlier than scheduled_day')

    probability = float(model.predict_proba(to_records(features))[0, 1])
    return Prediction(no_show_probability=round(probability, 4),
                      will_miss=probability >= THRESHOLD,
                      threshold=THRESHOLD)
