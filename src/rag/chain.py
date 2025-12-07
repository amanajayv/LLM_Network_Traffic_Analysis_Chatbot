import os
import sys

# --- 🔧 PATH FIX: Add project root to system path ---
# This tells Python to look 2 folders up (../../) to find the 'src' package
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)
# ---------------------------------------------------

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Updated imports for new LangChain version
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from src.rag.vector_db import setup_chromadb

# Load environment variables (for GOOGLE_API_KEY)
load_dotenv()

# --- Configuration ---
LLM_MODEL = "gemini-2.5-flash"
# ---


def format_docs(docs):
    """Formats the retrieved documents into a single string for the LLM context."""
    return "\n\n---\n\n".join([doc.page_content for doc in docs])


def initialize_rag_chain():
    """Initializes the complete RAG chain: Retriever + LLM."""

    # 1. Initialize Gemini LLM
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        print("❌ ERROR: GOOGLE_API_KEY not found in .env file.")
        return None

    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.0)

    # 2. Initialize Retriever
    # We pass None because we expect the vectorstore to be created by vector_db.py first
    vectorstore = setup_chromadb(processed_data_path=None)
    if vectorstore is None:
        print(
            "⚠️ Vector Store not found! Please run 'python src/rag/vector_db.py' first."
        )
        return None

    retriever = vectorstore.as_retriever(k=5)

    # 3. Define the Prompt Template
    template = """
    You are an expert Cyber Security Analyst specializing in network traffic analysis.
    Your goal is to detect and classify potential cyber threats based on provided network flow data.

    CONTEXT (Network Logs Retrieved by Semantic Search):
    {context}
    
    ---
    
    QUESTION: {question}

    Based ONLY on the provided CONTEXT (the network logs):
    1. Classify the traffic (e.g., BENIGN, DDoS, Brute Force).
    2. Explain why you classified it that way (e.g., high packet count, long duration).
    3. Recommend a high-level mitigation action (e.g., block the port, set a rate limit).
    
    Provide your analysis in a concise, bulleted list format.
    """

    prompt = ChatPromptTemplate.from_template(template)

    # 4. Build the RAG Chain
    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
    )

    return rag_chain


if __name__ == "__main__":
    rag_chain = initialize_rag_chain()

    if rag_chain:
        print("\n--- RAG Analysis Ready ---")

        # Test Query
        query = (
            "Analyze the traffic showing abnormal flow duration and high packet counts."
        )

        print(f"\nUser Query: {query}")

        # Invoke the chain
        try:
            response = rag_chain.invoke(query)
            print("\n--- LLM ANALYSIS ---")
            print(response.content)
        except Exception as e:
            print(f"\n❌ API Error: {e}")
# RAG Chain for Cyber Security Network Traffic Analysis using Gemini LLM
