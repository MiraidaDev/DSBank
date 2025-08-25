from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import sklearn
bank_app = FastAPI()

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')


class PersonSchema(BaseModel):
    person_age: float
    person_income: float
    person_emp_exp: int
    person_home_ownership: str
    loan_amnt: float
    loan_int_rate: float
    credit_score: int


@bank_app.post('/predict')
async def predict(person: PersonSchema):
    person_dict = person.dict()
    home_ownership = person_dict.pop('person_home_ownership')

    owner_1_or_0 = [
        1 if home_ownership == 'OTHER' else 0,
        1 if home_ownership == 'OWN' else 0,
        1 if home_ownership == 'RENT' else 0
    ]

    features = list(person_dict.values()) + owner_1_or_0
    scaled = scaler.transform([features])
    pred = model.predict(scaled)[0]
    prob = model.predict_proba(scaled)[0][1]
    print(model.predict_proba(scaled))

    return {"approved": bool(pred), "probability": {round(prob, 2)}}




