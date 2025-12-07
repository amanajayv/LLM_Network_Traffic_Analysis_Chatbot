import streamlit as st
import os
import sys

# --- PATH SETUP ---
# Add the project root to sys.path so we can import from src
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.preprocessing.pcap_processor import process_network_csv
from src.rag.vector_db import setup_chromadb
from src.rag.chain import initialize_rag_chain

# --- PAGE CONFIG ---
st.set_page_config(page_title="AI Network Guardian", page_icon="🛡️", layout="wide")

st.title("🛡️ AI Network Guardian")
st.markdown("### Intelligent Threat Analysis using RAG & Gemini")

# --- SIDEBAR: CONFIGURATION ---
with st.sidebar:
    st.header("⚙️ Configuration")

    # Check for API Key
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("⚠️ GOOGLE_API_KEY not found! Please check your .env file.")
        st.stop()
    else:
        st.success("✅ Gemini API Key Detected")

    # Button to Re-index Data
    st.subheader("1. Data Knowledge Base")
    if st.button("🔄 Re-build Knowledge Base"):
        with st.spinner("Processing data and building vectors..."):
            # Define paths
            base_dir = os.getcwd()
            raw_path = os.path.join(
                base_dir,
                "data",
                "raw",
                "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
            )
            processed_path = os.path.join(
                base_dir, "data", "processed", "network_traffic.csv"
            )

            # 1. Process CSV
            if os.path.exists(raw_path):
                process_network_csv(raw_path, processed_path)
                st.info("CSV Processed.")
            else:
                st.error(f"Raw file not found: {raw_path}")

            # 2. Build Vector DB
            if os.path.exists(processed_path):
                # Force clean rebuild
                import shutil

                if os.path.exists("vectorstore"):
                    shutil.rmtree("vectorstore")

                setup_chromadb(processed_path)
                st.success("✅ Knowledge Base Updated!")
            else:
                st.error("Processing failed.")

# --- MAIN CHAT INTERFACE ---
st.subheader("2. Threat Analysis Chat")

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input(
    "Describe the suspicious activity (e.g., 'Analyze traffic on port 80')"
):
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate Response
    with st.chat_message("assistant"):
        with st.spinner("🤖 Analyst is thinking..."):
            try:
                # Initialize the chain
                rag_chain = initialize_rag_chain()

                if rag_chain:
                    response = rag_chain.invoke(prompt)
                    answer = response.content

                    st.markdown(answer)

                    # Add assistant response to history
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )
                else:
                    st.error("Failed to initialize AI Chain. Check logs.")
            except Exception as e:
                st.error(f"An error occurred: {e}")
