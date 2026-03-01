from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="Email Threat Detection API")

# Load your ML files
model = joblib.load("email_threat_logistic_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# Request model
class Email(BaseModel):
    content: str

@app.get("/")
def root():
    return {"message": "Email Threat Detection API Running"}

@app.post("/predict")
def predict_email(email: Email):
    try:
        # 1️⃣ Transform email text
        vectorized_email = vectorizer.transform([email.content])

        # 2️⃣ Predict label index
        prediction_index = model.predict(vectorized_email)

        # 3️⃣ Decode label safely
        label = label_encoder.inverse_transform(prediction_index.ravel())[0]

        # 4️⃣ Get probability score
        confidence = model.predict_proba(vectorized_email).max()

        # 5️⃣ Return JSON response
        return {
            "label": label,  # Safe or Phishing
            "confidence": round(float(confidence), 2),
            "prediction": int(prediction_index[0]),
            "explanation": "Contains suspicious links or urgent keywords"
        }

    except Exception as e:
        # Show exact error in JSON (instead of 500 Internal Server Error)
        return {"error": str(e)}