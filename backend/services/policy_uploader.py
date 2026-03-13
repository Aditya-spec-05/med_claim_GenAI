import os
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.vector_stores.supabase import SupabaseVectorStore
from llama_index.embeddings.ollama import OllamaEmbedding

# Load .env from the parent (backend) directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

# 1. Setup Local AI (768 Dimensions)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

def upload_policy(file_path, user_id):
    db_url = os.getenv("DATABASE_URL")
    
    # 2. Connect with EXPLICIT 768 dimension
    vector_store = SupabaseVectorStore(
        postgres_connection_string=db_url,
        collection_name="user_knowledge", # Matches your screenshot
        dimension=768                    # Matches nomic-embed-text
    )
    
    # 3. Read the Policy File
    print(f"📖 Reading: {file_path}")
    reader = SimpleDirectoryReader(input_files=[file_path])
    documents = reader.load_data()
    
    # 4. Attach User ID for privacy
    for doc in documents:
        doc.metadata = {"user_id": user_id}
    
    # 5. Index and Upload
    print("🧠 Embedding and uploading to Supabase...")
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    VectorStoreIndex.from_documents(
        documents, 
        storage_context=storage_context,
        show_progress=True
    )
    print(f"\n✅ SUCCESS: '{os.path.basename(file_path)}' is now in Supabase.")

if __name__ == "__main__":
    # Ensure sample_policy.txt is in your backend folder
    policy_path = os.path.join(BASE_DIR, "sample_policy.txt")
    
    if os.path.exists(policy_path):
        upload_policy(policy_path, "aditya_test_001")
    else:
        print(f"❌ Error: Create '{policy_path}' first.")