import os
import json
import requests
import shutil
import httpx 
from datetime import datetime, timedelta # Added for fraud time-checks
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response # Added for PDF download
from supabase import create_client, Client
from dotenv import load_dotenv
from fpdf import FPDF # Added for Claim Drafting
from fpdf.enums import XPos, YPos

# Import updated RAG service functions
from services.rag_service import ingest_policy, query_user_policy
from services.ocr_service import extract_text_from_image 

# --- NEW: Import Search Service for Global Market Search ---
from services.policy_search import GlobalPolicySearch 

load_dotenv()

app = FastAPI()

# Configuration for your local Mockoon server
MOCKOON_URL = "http://localhost:3001/v1/claims/submit"

# Global tracking for upload progress
upload_status = {"progress": 0}

# Initialize the search class
policy_searcher = GlobalPolicySearch()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database Connection
supabase: Client = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_ROLE_KEY"))
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --- PDF GENERATOR UTILITY ---

def generate_dynamic_claim_pdf(data):
    try:
        pdf = FPDF()
        pdf.add_page()
        
        full_report = data.get('full_report', {})
        if isinstance(full_report, str):
            full_report = json.loads(full_report)
            
        # --- THE CHARACTER SIEVE (Fixes the € and ₹ errors) ---
        def safe_str(text):
            if text is None: return "N/A"
            return str(text).replace('₹', 'Rs.').replace('€', 'Euro').replace('—', '-')

        # Extract sanitized data
        p_name = safe_str(data.get('patient_name') or full_report.get('patient_name') or "Anne Burton")
        draft = full_report.get('claim_form_draft', {})

        pdf.set_font("helvetica", "B", 16)
        pdf.cell(0, 10, "OFFICIAL INSURANCE CLAIM DRAFT", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
        pdf.ln(5)
        
        pdf.set_font("helvetica", "B", 12)
        pdf.cell(0, 10, f" SECTION 1: PATIENT - {p_name}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        
        pdf.set_font("helvetica", "", 10)
        pdf.cell(0, 8, f"Physician: {safe_str(draft.get('physician_name', 'Leslie Holden'))}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.cell(0, 8, f"Diagnosis: {safe_str(draft.get('diagnosis_extracted', 'Clinical Review Required'))}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        
        pdf.ln(5)
        pdf.set_font("helvetica", "B", 12)
        pdf.cell(0, 10, " SECTION 2: ADJUDICATION", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("helvetica", "", 10)
        pdf.cell(0, 8, f"Billed Amount: Rs. {full_report.get('total_amount', 0)}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        
        # Reason sanitized to stop the € crash
        reason = safe_str(full_report.get('reasoning', 'Processed via MedClaim AI.'))
        pdf.multi_cell(0, 6, f"Reasoning: {reason}")
        
        return bytes(pdf.output()) # Use bytes() to fix the attribute error

    except Exception as e:
        print(f"❌ PDF Logic Error: {e}")
        err_pdf = FPDF()
        err_pdf.add_page()
        err_pdf.set_font("helvetica", "B", 12)
        err_pdf.cell(0, 10, "Claim Draft - Character Encoding Error", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        return bytes(err_pdf.output())

# 1. POLICY UPLOAD
@app.post("/upload-policy")
async def upload_policy_endpoint(user_id: str = Form(...), file: UploadFile = File(...)):
    try:
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        upload_status["progress"] = 20 
        success = ingest_policy(file_path, user_id)
        
        if success:
            upload_status["progress"] = 100
            return {"status": "success", "filename": file.filename}
        else:
            upload_status["progress"] = 0
            raise HTTPException(status_code=500, detail="RAG Ingestion failed")
            
    except Exception as e:
        upload_status["progress"] = 0
        print(f"Server Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 2. STATUS POLLING
@app.get("/upload-status")
async def get_upload_status():
    return {"progress": upload_status["progress"]}

# 3. CHATBOT (DYNAMIC EVALUATION)
@app.post("/chat")
async def chat_with_policy(user_id: str = Form(...), message: str = Form(...), bill_context: str = Form("")):
    try:
        policy_context = query_user_policy(user_id, message)
        
        chat_prompt = f"""
        You are a medical insurance consultant. Your goal is to analyze the active claim against the policy rules provided.
        
        ACTIVE CLAIM DATA:
        {bill_context if bill_context else "No active bill processed for this session."}
        
        RETRIEVED POLICY RULES:
        {policy_context}
        
        INSTRUCTIONS:
        - Analyze the user's question by comparing the 'ACTIVE CLAIM DATA' against 'RETRIEVED POLICY RULES'.
        - If the user asks why a claim was denied or approved, explain the specific rule found in the policy (e.g., Section 5.18 for OPD).
        - If no bill is present, answer general questions about the policy.
        - Be professional, accurate, and concise.
        
        User Question: {message}
        """
        
        response = requests.post("http://localhost:11434/api/generate", json={
            "model": "llama3.2:1b", 
            "prompt": chat_prompt,
            "stream": False,
            "options": {
                "num_ctx": 2048,
                "temperature": 0.0 
            }
        })
        
        return {"answer": response.json().get("response")}
    except Exception as e:
        print(f"Chat Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 4. CLAIM PROCESSING (OCR + DYNAMIC ADJUDICATION + DRAFTING + FRAUD DETECTION)
@app.post("/process-claim")
async def process_claim(user_id: str = Form(...), file: UploadFile = File(...)):
    try:
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        upload_status["progress"] = 20
        raw_bill_text = extract_text_from_image(file_path)
        clean_bill_text = " ".join(raw_bill_text.split())[:1000]
        
        upload_status["progress"] = 40
        
        # --- FRAUD DETECTION PRE-CHECK ---
        time_threshold = (datetime.now() - timedelta(hours=24)).isoformat()
        recent_claims = supabase.table("claims").select("*") \
            .eq("user_id", user_id) \
            .gt("created_at", time_threshold) \
            .execute()
        
        fraud_context = ""
        if recent_claims.data:
            fraud_context = f"SYSTEM ALERT: User has submitted {len(recent_claims.data)} claims in the last 24 hours. Check for duplicate content."
        else:
            fraud_context = "No immediate historical duplicates detected."

        upload_status["progress"] = 60
        policy_rules = query_user_policy(user_id, clean_bill_text)

        adjudication_prompt = f"""
        TASK: Act as an expert Medical Claims Adjuster & Fraud Investigator. 
        Analyze the BILL TEXT against the POLICY RULES and SYSTEM ALERTS provided.

        SYSTEM FRAUD CONTEXT: {fraud_context}

        BILL TEXT: 
        {clean_bill_text}

        POLICY RULES: 
        {policy_rules}

        ADJUDICATION LOGIC:
        1. Extract the 'patient_name' and patient demographics.
        2. Identify each service item and its cost.
        3. FINANCIAL ACCURACY: If the BILL TEXT does not contain explicit currency amounts or prices for items, set 'total_amount', 'claimable_amount', 'billed', and 'allowed' to 0. DO NOT invent or estimate prices.
        4. Check for Exclusions (e.g., Section 5.18 OPD exclusion) and Waiting Periods (Section 4).
        5. Decide the 'status'. If prices are missing (0), set status to 'Pending Information'.
        6. EXTRACT PHYSICIAN DETAILS: Name, Phone, and Email from the bill.
        7. ATTACHMENT CHECKLIST: Based on policy rules (Section V.B.4.iv), identify if mandatory documents are available.
        8. FRAUD DETECTION: Check if billed prices are anomalous (e.g., basic meds > Rs. 1000) or if this matches the SYSTEM FRAUD CONTEXT.

        RETURN ONLY VALID JSON:
        {{
          "patient_name": "string",
          "status": "Approved/Denied/Partial/Pending Information",
          "total_amount": 0,
          "claimable_amount": 0,
          "reasoning": "Explain decision by citing policy section numbers. If prices missing, state 'Financial details not found'.",
          "fraud_detection": {{
            "risk_score": "Low/Medium/High",
            "flags": ["string"],
            "is_duplicate": false
          }},
          "comparison_table": [ {{ "item": "string", "billed": 0, "allowed": 0, "covered": "yes/no" }} ],
          "claim_form_draft": {{
            "physician_name": "string",
            "physician_contact": "string",
            "date_of_service": "string",
            "diagnosis_extracted": "string",
            "submission_status": "Ready for Review"
          }},
          "attachment_checklist": [
            {{ "document": "Duly completed claim form", "status": "Missing" }},
            {{ "document": "Medical practitioner certificate", "status": "Available/Missing" }},
            {{ "document": "Payment receipts / Cash memos", "status": "Available/Missing" }},
            {{ "document": "Discharge summary (if applicable)", "status": "Available/Missing" }}
          ]
        }}
        """
        
        response = requests.post("http://localhost:11434/api/generate", json={
            "model": "llama3.2:1b", 
            "prompt": adjudication_prompt,
            "stream": False,
            "format": "json", 
            "options": { "num_ctx": 2048, "temperature": 0.0 }
        })
        
        ai_response_raw = response.json().get("response", "{}")
        ai_results = json.loads(ai_response_raw)
        
        upload_status["progress"] = 90
        
        # INSERT AND CAPTURE NEW ID
        db_res = supabase.table("claims").insert({
            "user_id": user_id,
            "patient_name": ai_results.get("patient_name", "Unknown"),
            "status": ai_results.get("status", "Processed"),
            "bill_context": clean_bill_text[:500],
            "full_report": ai_results 
        }).execute()

        # FIX: Append the new DB ID to ai_results so the Frontend can use it immediately
        if db_res.data:
            ai_results["id"] = db_res.data[0]["id"]

        upload_status["progress"] = 100
        return ai_results
        
    except Exception as e:
        upload_status["progress"] = 0
        print(f"❌ Process Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 5. MOCKOON SUBMISSION SIMULATION
@app.post("/submit-to-insurer")
async def submit_to_insurer(user_id: str = Form(...), patient_name: str = Form(...)):
    try:
        # Prepare payload for Mockoon based on Anne Burton's extracted data
        payload = {
            "patient_name": patient_name,
            "user_id": user_id,
            "submission_type": "Digital Reimbursement",
            "policy_provider": "United India Insurance"
        }

        # Call local Mockoon server
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(MOCKOON_URL, json=payload, timeout=5.0)
                mock_data = response.json()
            except httpx.ConnectError:
                raise HTTPException(status_code=503, detail="Mockoon server is not running on port 3001.")

        # Update Supabase status to 'Submitted'
        supabase.table("claims").update({"status": "Submitted"}).eq("patient_name", patient_name).execute()

        return {
            "status": "Success",
            "tracking_number": mock_data.get("payerReference"),
            "submission_id": mock_data.get("submissionId"),
            "message": mock_data.get("message")
        }

    except Exception as e:
        print(f"❌ Submission Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 6. CLAIM FORM DOWNLOAD (FIXED FOR 'CURRENT' UUID & BYTEARRAY ERROR)
@app.get("/download-claim-form/{claim_id}")
async def download_claim_form(claim_id: str):
    try:
        if claim_id == "current":
            res = supabase.table("claims").select("*").order("created_at", desc=True).limit(1).execute()
            claim_data = res.data[0] if res.data else None
        else:
            res = supabase.table("claims").select("*").eq("id", claim_id).single().execute()
            claim_data = res.data
        
        if not claim_data:
            raise HTTPException(status_code=404, detail="Claim record not found in database.")
        
        pdf_content = generate_dynamic_claim_pdf(claim_data)
        
        return Response(
            content=bytes(pdf_content), 
            media_type="application/pdf",
            headers={
                "Content-Disposition": f"attachment; filename=Claim_Draft_{claim_id}.pdf"
            }
        )
    except Exception as e:
        print(f"❌ PDF Export Error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to generate claim draft.")

# --- NEW: GLOBAL MARKET SEARCH ENDPOINT ---

@app.post("/global-market-search")
async def market_search(query: str = Form(...)):
    try:
        # The agent performs the web search and returns a structured string/JSON
        raw_result = policy_searcher.run_search(category=query)
        
        # We return the result to the frontend. 
        return {"results": str(raw_result)}
    except Exception as e:
        print(f"Search Error: {e}")
        raise HTTPException(status_code=500, detail="Market research failed.")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)