import streamlit as st
import requests

API_BASE_URL = "http://127.0.0.1:8000"

ASK_URL = f"{API_BASE_URL}/ask"
UPLOAD_URL = f"{API_BASE_URL}/upload"
DOCUMENTS_URL = f"{API_BASE_URL}/documents"

st.set_page_config(
    page_title="Enterprise AI Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("Enterprise AI Knowledge Assistant")
st.caption("Upload enterprise documents and ask questions using AI.")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "refresh_documents" not in st.session_state:
    st.session_state.refresh_documents = False


# Function to retrieve documents
def get_documents():
    response = requests.get(DOCUMENTS_URL, timeout=30)
    response.raise_for_status()
    return response.json().get("documents", [])


# Sidebar
with st.sidebar:

    st.header("Knowledge Assistant")
    st.info("Powered by FastAPI, Ollama and ChromaDB")

    # PDF upload
    st.subheader("Upload PDF documents")

    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"]
    )

    if st.button(
        "Upload and process PDF",
        disabled=uploaded_file is None
    ):
        with st.spinner("Processing your PDF..."):
            try:
                response = requests.post(
                    UPLOAD_URL,
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf"
                        )
                    },
                    timeout=300
                )

                response.raise_for_status()
                result = response.json()

                st.success(result["message"])

                st.write(f"**Filename:** {result['filename']}")
                st.write(f"**Pages processed:** {result['pages_processed']}")
                st.write(f"**Chunks created:** {result['chunks_created']}")
                st.write(f"**Chunks stored:** {result['chunks_stored']}")

                st.session_state.refresh_documents = True

            except requests.RequestException as error:
                st.error(f"PDF upload failed: {error}")

    st.divider()

    # Document management
    st.subheader("Manage Documents")

    if st.button("Refresh document list"):
        st.session_state.refresh_documents = True

    try:
        documents = get_documents()

        if documents:
            st.caption(f"Total documents: {len(documents)}")

            for document in documents:

                document_id = document["document_id"]
                filename = document["filename"]

                with st.expander(filename):

                    st.caption("Document ID")
                    st.code(document_id)

                    if st.button(
                        "Delete document",
                        key=f"delete_{document_id}"
                    ):
                        try:
                            delete_response = requests.delete(
                                f"{DOCUMENTS_URL}/{document_id}",
                                timeout=30
                            )

                            delete_response.raise_for_status()

                            st.success("Document deleted successfully.")
                            st.rerun()

                        except requests.RequestException as error:
                            st.error(f"Delete failed: {error}")

        else:
            st.info("No documents uploaded yet.")

    except requests.RequestException as error:
        st.error(f"Unable to load documents: {error}")

    st.divider()

    # Conversation management
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()


# Chat history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("View sources"):

                for source in message["sources"]:
                    st.write(
                        f'{source["source"]} - Page {source["page"]}'
                    )


# Chat input
question = st.chat_input(
    "Ask your enterprise knowledge assistant..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching enterprise documents..."):

            try:
                response = requests.post(
                    ASK_URL,
                    json={"question": question},
                    timeout=180
                )

                response.raise_for_status()

                result = response.json()

                answer = result["answer"]
                sources = result.get("sources", [])

                st.markdown(answer)

                if sources:

                    with st.expander("View sources"):

                        for source in sources:
                            st.write(
                                f'{source["source"]} - Page {source["page"]}'
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except requests.RequestException as error:
                st.error(
                    f"Unable to connect to AI backend: {error}"
                )
