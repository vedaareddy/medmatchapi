from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import os
from supabase import create_client, Client
from dotenv import load_dotenv
import pickle

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

app = FastAPI()

# Define request and response models
class SymptomsRequest(BaseModel):
    symptoms: List[str]

class DoctorResponse(BaseModel):
    id: int
    name: str
    rating: float
    specialization: str

# Load your pre-trained symptom→illness model
MODEL_PATH = "trainmodel.pkl"
with open(MODEL_PATH, "rb") as f:
    symptom_model, all_symptoms = pickle.load(f)

@app.post("/match_by_symptoms", response_model=List[DoctorResponse])
def match_by_symptoms(req: SymptomsRequest):
    if not req.symptoms:
        raise HTTPException(status_code=400, detail="No symptoms provided")

    binary_input = [1 if symptom in req.symptoms else 0 for symptom in all_symptoms]
    illness_prediction = symptom_model.predict([binary_input])[0]

    doctors_resp = supabase.table("doctors") \
        .select("id, name, rating, specialization, is_active") \
        .eq("is_active", True) \
        .execute()

    if not doctors_resp.data:
        raise HTTPException(status_code=404, detail="No active doctors found")

    matched = []
    for doc in doctors_resp.data:
        if doc["specialization"].lower() == illness_prediction.lower():
            matched.append({
                "id": doc["id"],
                "name": doc.get("name", "Unknown"),
                "rating": doc.get("rating", 0),
                "specialization": doc["specialization"]
            })

    matched.sort(key=lambda x: x["rating"], reverse=True)

    if not matched:
        raise HTTPException(status_code=404, detail=f"No doctors found for predicted illness: {illness_prediction}")

    return matched
