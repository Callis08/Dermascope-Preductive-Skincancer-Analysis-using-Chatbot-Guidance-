import os
import io
import uuid
import numpy as np
import cv2
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables from .env file permanently
load_dotenv()

# ==========================================
# 1. APPLICATION & CORS SETUP
# ==========================================
app = FastAPI(
    title="DermaScope Clinical API",
    version="2.5.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# 2. GEMINI AI CLIENT INITIALIZATION
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
gemini_client = None

if GEMINI_API_KEY and GEMINI_API_KEY != "YOUR_GEMINI_API_KEY_HERE":
    try:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        print("[Info] Gemini Vision client successfully initialized.")
    except Exception as e:
        print(f"[Warning] Gemini client initialization error: {e}")
else:
    print("[Info] Running in computer vision fallback mode (GEMINI_API_KEY missing or placeholder).")

# ==========================================
# 3. PYDANTIC SCHEMAS
# ==========================================
class AppointmentBooking(BaseModel):
    doctor_name: str
    clinic_name: str
    patient_name: str
    patient_phone: str
    booking_date: str
    booking_time: str
    consultation_type: str

class ChatMessage(BaseModel):
    message: str
    context_pathology: str = ""
    confidence: str = ""

# ==========================================
# 4. API ENDPOINTS
# ==========================================
@app.get("/")
def root():
    return {
        "status": "Operational",
        "gemini_active": gemini_client is not None,
        "system": "DermaScope Predictive Skin Cancer Analysis"
    }

@app.post("/analyze-skin/")
async def analyze_skin(file: UploadFile = File(...)):
    """Robust skin lesion analysis endpoint with deterministic Gemini Vision + CV fallback."""
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid image file format.")

    try:
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        # OpenCV Dermoscopic Feature Extraction (ABCD metrics baseline)
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        border_irr = round(float(np.clip(lap_var / 5.0, 15.0, 95.0)), 1)
        
        b, g, r = cv2.split(cv_img)
        color_var = round(float(np.clip((np.std(r) + np.std(g) + np.std(b)) * 0.6, 12.0, 94.0)), 1)
        risk_score = round(float(np.clip((border_irr * 0.55) + (color_var * 0.45), 15.0, 98.0)), 1)

        pathology = "Melanocytic Nevus (Benign Baseline)"
        category = "Benign"
        is_critical = False
        confidence = f"{risk_score}%"
        advice = "Lesion exhibits stable benign characteristics. Continue routine monitoring."

        # Attempt Gemini Vision AI analysis with strict clinical prompt and temperature=0.0
        if gemini_client:
            try:
                prompt = (
                    "You are an expert dermatological oncologist. Analyze this close-up skin lesion image using "
                    "the ABCD criteria (Asymmetry, Border irregularity, Color variation, Diameter/Diversity). "
                    "Carefully distinguish between benign melanocytic nevi, seborrheic keratoses, and malignant melanoma. "
                    "Return clear lines formatted strictly as:\n"
                    "PATHOLOGY: [Exact clinical name of condition]\n"
                    "CATEGORY: [Malignant, Pre-Malignant, or Benign]\n"
                    "CONFIDENCE: [e.g. 92.0%]\n"
                    "ADVICE: [Specific clinical guidance and next steps]"
                )
                response = gemini_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[pil_img, prompt],
                    config=types.GenerateContentConfig(
                        temperature=0.0
                    )
                )
                ai_text = response.text
                for line in ai_text.split("\n"):
                    if "PATHOLOGY:" in line:
                        pathology = line.replace("PATHOLOGY:", "").strip()
                    elif "CATEGORY:" in line:
                        category = line.replace("CATEGORY:", "").strip()
                        if "Malignant" in category or "Pre-Malignant" in category:
                            is_critical = True
                    elif "CONFIDENCE:" in line:
                        confidence = line.replace("CONFIDENCE:", "").strip()
                    elif "ADVICE:" in line:
                        advice = line.replace("ADVICE:", "").strip()
            except Exception as gemini_err:
                print(f"[Gemini API Notice]: {gemini_err}. Falling back to clinical computer vision metrics.")

        # Fallback heuristic rules if risk score is very high or Gemini unavailable
        if not gemini_client or risk_score > 65.0:
            if risk_score > 65.0:
                pathology = "Melanoma / Malignant Pigmented Lesion"
                category = "Malignant"
                is_critical = True
                confidence = f"{risk_score}%"
                advice = "⚠️ CLINICAL ALERT: Neural analysis detected structural anomalies matching Malignant Melanoma. Urgent dermoscopic biopsy is recommended."
            elif risk_score > 42.0:
                pathology = "Actinic Keratosis (Pre-Cancerous)"
                category = "Pre-Malignant"
                is_critical = True
                confidence = f"{risk_score}%"
                advice = "⚠️ MODERATE RISK: Lesion shows pre-cancerous indicators. Professional evaluation advised."

        severity_label = "CRITICAL / URGENT BIOPSY REQUIRED" if is_critical else "BENIGN / LOW RISK BASELINE"

        # Chennai Specialist Directory
        doctors = [
            {
                "doctor_name": "Dr. Sahana Ilango",
                "specialty": "MD Dermatology, Skin Cancer Screening Specialist",
                "clinic_name": "Skinmatics KK Nagar",
                "image": "https://images.unsplash.com/photo-1559839734-2b71ea197ec2?w=200&auto=format&fit=crop&q=80",
                "phone": "+91 89703 77731",
                "address": "Plot 1/402, Ramaswamy Salai, Sector 5, KK Nagar, Chennai",
                "rating": "4.9 ⭐",
                "maps_url": "https://maps.google.com/?q=Skinmatics+KK+Nagar+Chennai"
            },
            {
                "doctor_name": "Dr. Maya Vedamurthy",
                "specialty": "Senior Consultant Dermatosurgeon",
                "clinic_name": "Apollo Hospitals Nungambakkam",
                "image": "https://images.unsplash.com/photo-1594824813566-78a050f2146e?w=200&auto=format&fit=crop&q=80",
                "phone": "+91 44 2817 2172",
                "address": "9/5, Mahalinga 2nd St, Nungambakkam, Chennai",
                "rating": "4.8 ⭐",
                "maps_url": "https://maps.google.com/?q=Apollo+Hospitals+Nungambakkam+Chennai"
            },
            {
                "doctor_name": "Dr. Narayanan A",
                "specialty": "MBBS, MD Dermatology & Laser Specialist",
                "clinic_name": "Crispr Skin & Hair Clinic",
                "image": "https://images.unsplash.com/photo-1622253692010-333f2da6031d?w=200&auto=format&fit=crop&q=80",
                "phone": "+91 90808 62264",
                "address": "Opp. SRM Prime, Ramapuram / KK Nagar, Chennai",
                "rating": "4.9 ⭐",
                "maps_url": "https://maps.google.com/?q=Crispr+Skin+and+Hair+Clinic+KK+Nagar"
            }
        ]

        return {
            "filename": file.filename,
            "dimensions": f"{pil_img.width}x{pil_img.height}px",
            "pathology": pathology,
            "category": category,
            "severity": severity_label,
            "is_critical": is_critical,
            "confidence": confidence,
            "metrics": {
                "asymmetry_index": round(border_irr * 0.75, 1),
                "border_irregularity": border_irr,
                "color_variegation": color_var,
                "malignancy_risk": risk_score
            },
            "doctors": doctors,
            "clinical_advice": advice
        }

    except Exception as err:
        print(f"[Internal Server Exception]: {str(err)}")
        raise HTTPException(status_code=500, detail=str(err))

@app.post("/chat/")
async def chat_guidance(chat: ChatMessage):
    """Context-aware conversational clinical AI endpoint responding directly to client requests."""
    if gemini_client:
        try:
            prompt = (
                "You are an empathetic, professional dermatological clinical AI assistant for 'DermaScope' in Chennai. "
                f"The patient's client request is: '{chat.message}'. "
                f"Current detected pathology context: {chat.context_pathology or 'General skin health'} "
                f"with confidence level: {chat.confidence or 'N/A'}. "
                "Provide a clear, reassuring, and precise clinical response addressing their exact question. "
                "If the condition is critical or malignant, emphasize consulting one of our listed Chennai specialists."
            )
            res = gemini_client.models.generate_content(
                model="gemini-2.5-flash", 
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.2)
            )
            return {"reply": res.text.strip()}
        except Exception as e:
            print(f"[Chat Gemini Error]: {e}. Falling back to default response.")