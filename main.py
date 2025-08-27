from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel
import joblib


model = joblib.load('b_model.pkl')
scaler = joblib.load('b_scaler.pkl')


bank_app = FastAPI()

in_home = ['OTHER', 'OWN', 'RENT']


class Person(BaseModel):
    person_age: int
    person_income: float
    person_emp_exp: int
    person_home_ownership: str
    loan_amnt: int
    loan_int_rate: float
    credit_score: int


@bank_app.post('/predict/')
async def predict(person: Person):
    person_dict = dict(person)

    new_home = person_dict.pop('person_home_ownership')
    home1_0 = [1 if new_home == i else 0 for i in in_home]

    new_data = list(person_dict.values()) + home1_0

    scaler_data = scaler.transform([new_data])
    prediction = model.predict(scaler_data)[0]
    proba = model.predict_proba(scaler_data)[0][1]

    return {'loan status': 'Берилет' if int(prediction) == 1 else 'Баш тартылды', 'ыктымалдуулук:': f'{round(proba) * 100}%'}


if __name__ == '__main__':
    uvicorn.run(bank_app, host='127.0.0.1', port=8000)
