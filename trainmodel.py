import pickle
from sklearn.ensemble import RandomForestClassifier

all_symptoms = [
    "fever", "cough", "headache", "chest pain", "shortness of breath",
    "sore throat", "rash", "fatigue", "nausea", "dizziness",
    "abdominal pain", "joint pain", "blurred vision", "burning urination", "back pain"
]

X = [
    [1,1,0,0,0,1,0,0,0,0,0,0,0,0,0],  # ENT
    [0,1,0,1,1,0,0,1,0,0,0,0,0,0,0],  # Pulmonologist
    [0,0,1,1,1,0,0,0,0,1,0,0,0,0,0],  # CardiologisT
    [0,0,1,0,0,0,0,1,1,1,0,0,0,0,0],  # Neurologist
    [0,0,1,0,0,0,0,1,1,1,0,0,1,0,0],  # Psychiatrist
    [0,0,0,0,0,0,0,1,0,0,1,0,0,1,1],  # Urologist
    [0,0,0,0,0,0,0,0,1,0,1,1,0,0,0],  # Gynecologist
    [0,0,0,0,0,0,0,0,0,1,0,0,1,0,0],  # Ophthalmologist
    [0,0,0,0,0,0,0,1,1,0,1,0,0,0,1],  # Gastroenterologist
]

y = [
    "ENT", "Pulmonologist", "Cardiologist", "Neurologist",
    "Psychiatrist", "Urologist", "Gynecologist", "Ophthalmologist", "Gastroenterologist"
]

model = RandomForestClassifier()
model.fit(X, y)

with open("trainmodel.pkl", "wb") as f:
    pickle.dump((model, all_symptoms), f)
