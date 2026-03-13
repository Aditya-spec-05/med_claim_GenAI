import os
import json
import warnings # Added for silencing warnings
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, StorageContext, Settings, Document, SimpleDirectoryReader
from llama_index.vector_stores.supabase import SupabaseVectorStore
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter

# Silence the covering index warning globally in this session
warnings.filterwarnings("ignore", message=".*covering index.*")

# 1. Import your specific OCR function
from .ocr_service import extract_text_from_image

# Load environment
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

# 2. MODEL SETTINGS (Optimized for your Lenovo V14 MX330)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")
Settings.llm = Ollama(model="llama3.2:1b", request_timeout=300.0) 
Settings.chunk_size = 512 
Settings.chunk_overlap = 50

# 3. SUPABASE CONNECTION
vector_store = SupabaseVectorStore(
    postgres_connection_string=os.getenv("DATABASE_URL"),
    collection_name="user_knowledge",
    schema_name="vecs", 
    dimension=768                    
)

def ingest_policy(file_path: str, user_id: str):
    """
    Handles PDF and Camera Scans. Uses your EasyOCR service for images.
    """
    try:
        documents = []
        file_ext = os.path.splitext(file_path)[1].lower()

        if file_ext in ['.png', '.jpg', '.jpeg']:
            print(f"📸 Calling EasyOCR for scan: {file_path}")
            scanned_text = extract_text_from_image(file_path)
            
            if "Error" in scanned_text:
                raise Exception(scanned_text)

            documents = [Document(
                text=scanned_text, 
                metadata={
                    "user_id": user_id, 
                    "file_name": os.path.basename(file_path),
                    "source_type": "camera_scan"
                }
            )]
        else:
            # PDF Handling
            print(f"📖 Reading PDF: {file_path}")
            reader = SimpleDirectoryReader(input_files=[file_path])
            documents = reader.load_data()
            for doc in documents:
                doc.metadata = {
                    "user_id": user_id, 
                    "file_name": os.path.basename(file_path),
                    "source_type": "pdf_document"
                }

        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        VectorStoreIndex.from_documents(
            documents, 
            storage_context=storage_context, 
            show_progress=True 
        )

        # ==========================================================
        # INTEGRATED: Create/Verify the HNSW index natively via vecs
        # This updates library metadata and silences the UserWarning.
        # ==========================================================
        try:
            # vector_store._collection is the internal 'vecs' object
            vector_store._collection.create_index(measure="cosine_distance", method="hnsw")
            print("⚡ HNSW Index verified and library metadata updated.")
        except Exception as index_err:
            # If the index already exists, we log a note and continue
            print(f"ℹ️ Index Note: {index_err}")

        return True
    except Exception as e:
        print(f"❌ Ingestion Error: {e}")
        return False

def query_user_policy(user_id: str, medical_text: str):
    """
    Analyzes medical bills and returns a JSON string for the report.
    """
    try:
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)
        
        # Security: only Aditya's documents
        filters = MetadataFilters(filters=[ExactMatchFilter(key="user_id", value=user_id)])
        query_engine = index.as_query_engine(filters=filters, similarity_top_k=5)
        
        # SYSTEM PROMPT FOR JSON OUTPUT
        prompt = (
            f"Bill Text: {medical_text}\n\n"
            "Analyze this bill against the user's policy. Check for waiting periods, "
            "room rent limits, and general exclusions. "
            "Return ONLY a JSON object in this format:\n"
            "{\n"
            '  "patient_name": "string",\n'
            '  "status": "Approved" or "Denied",\n'
            '  "reasoning": "cite policy section",\n'
            '  "total_amount": "number",\n'
            '  "claimable_amount": "number",\n'
            '  "comparison_table": [{"item": "string", "billed": 0, "allowed": 0, "covered": "yes/no"}]\n'
            "}"
        )
        
        response = query_engine.query(prompt)
        return str(response)
    except Exception as e:
        print(f"❌ Query Error: {e}")
        return json.dumps({"status": "Error", "reasoning": "RAG Service failed."})