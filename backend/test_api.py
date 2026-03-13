import requests

# 1. The URL of your running FastAPI server
URL = "http://127.0.0.1:8000/process-claim"

# 2. The test data
# Use the SAME user_id you used in policy_uploader.py
# Change from "aditya_test_001" to a valid UUID format
data = {"user_id": "aditya_test_001"}
# 3. The "Bill" image file
file_path = "test_bill.png" 

try:
    with open(file_path, "rb") as f:
        files = {"file": (file_path, f, "image/png")}
        print(f"🚀 Sending {file_path} to the AI for analysis...")
        
        response = requests.post(URL, data=data, files=files)
        
        if response.status_code == 200:
            result = response.json()
            print("\n--- AI CLAIM DECISION ---")
            print(f"Patient: {result.get('patient_name')}")
            print(f"Status: {result.get('status')}")
            print(f"Total Amount: {result.get('total_amount')}")
            print(f"Claimable: {result.get('claimable_amount')}")
            print(f"Reasoning: {result.get('reasoning')}")
        else:
            print(f"❌ Error {response.status_code}: {response.text}")

except FileNotFoundError:
    print(f"❌ Error: Could not find {file_path}. Please create the image first!")
except Exception as e:
    print(f"❌ Connection Error: {str(e)}")