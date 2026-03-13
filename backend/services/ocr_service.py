import os
import logging
import easyocr
import gc  # Garbage collector to free up RAM

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def extract_text_from_image(image_path: str):
    """
    Takes an image path, extracts text using EasyOCR, 
    and immediately flushes memory to prevent Llama 3.2 from crashing.
    """
    if not os.path.exists(image_path):
        return f"Error: File '{image_path}' not found."

    try:
        logger.info(f"📸 Starting OCR on {image_path}...")
        
        # 1. Initialize Reader INSIDE the function. 
        # This prevents the model from sitting in your RAM forever.
        # gpu=False is mandatory for your 4GB RAM limit.
        reader = easyocr.Reader(['en'], gpu=False) 

        # 2. Perform OCR
        # detail=0 returns a simple list of strings
        result = reader.readtext(image_path, detail=0)
        
        # 3. Join text
        extracted_text = " ".join(result) if result else "No text detected."

        # 4. MEMORY CLEANUP (Critical for your 3.6GiB limit)
        # We delete the reader object and call the garbage collector
        del reader
        gc.collect() 
        
        logger.info(f"✅ OCR Complete. Memory flushed for LLM processing.")
        return extracted_text

    except Exception as e:
        logger.error(f"❌ OCR processing failed: {str(e)}")
        return f"Error during OCR processing: {str(e)}"

# Standalone test logic
if __name__ == "__main__":
    test_file = "test_bill.png" 
    if os.path.exists(test_file):
        print(f"--- 🚀 Testing Memory-Optimized EasyOCR ---")
        text = extract_text_from_image(test_file)
        print(f"\n✅ RESULT: {text}")