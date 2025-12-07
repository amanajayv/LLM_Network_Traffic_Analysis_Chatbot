import os
import shutil
import pandas as pd
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# --- Configuration ---
CHROMA_PERSIST_DIR = "vectorstore"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
# ---


def setup_chromadb(processed_data_path):
    """
    Loads processed data, creates embeddings, and saves them to ChromaDB.
    Returns the Chroma vector store object.
    """

    # 1. Initialize Embedding Model
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    print(f"🤖 Initialized Embedding Model: {EMBEDDING_MODEL_NAME}")

    # 2. Check if Vector Store exists
    if os.path.exists(CHROMA_PERSIST_DIR) and os.path.isdir(CHROMA_PERSIST_DIR):
        # Quick check: is it empty?
        if not os.listdir(CHROMA_PERSIST_DIR):
            print("⚠️ Vector store directory exists but is empty. Re-indexing...")
        else:
            print("💾 Loading existing vector store from disk...")
            vectorstore = Chroma(
                persist_directory=CHROMA_PERSIST_DIR, embedding_function=embeddings
            )
            return vectorstore

    # 3. Load Processed Data (Only if we need to build the index)
    if not processed_data_path:
        print("❌ Error: No vector store found and no data path provided.")
        return None

    try:
        df = pd.read_csv(processed_data_path)
    except FileNotFoundError:
        print(f"❌ ERROR: Processed data not found at {processed_data_path}.")
        return None

    texts = df["text_description"].tolist()
    # Handle metadata (ensure values are strings/ints for Chroma)
    metadatas = df[["Label"]].astype(str).to_dict("records")

    print(f"⚙️ Indexing {len(texts)} documents into ChromaDB...")

    # 4. Create and Persist
    vectorstore = Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        metadatas=metadatas,
        persist_directory=CHROMA_PERSIST_DIR,
    )
    print(f"✅ Successfully indexed and saved to '{CHROMA_PERSIST_DIR}'")

    return vectorstore


if __name__ == "__main__":
    # Define paths
    base_dir = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    processed_file = os.path.join(base_dir, "data", "processed", "network_traffic.csv")

    # Force delete existing store for this test run to ensure a clean build
    if os.path.exists("vectorstore"):
        shutil.rmtree("vectorstore")
        print("🗑️ Deleted old vectorstore for clean setup.")

    vector_db = setup_chromadb(processed_file)

    if vector_db:
        print("\n--- Testing Retrieval ---")
        query = "Show me the logs for denial of service attacks"
        results = vector_db.similarity_search(query, k=3)

        print(f"Query: '{query}'")
        if not results:
            print("❌ No results found! Indexing might have failed.")
        else:
            print("\nRetrieved documents (top 3):")
            for i, doc in enumerate(results):
                print(f"{i + 1}. {doc.page_content[:100]}...")
