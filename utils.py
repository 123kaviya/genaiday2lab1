from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings
import numpy as np
from langchain_community.vectorstores import Chroma

def load_pdf(file_path):
    reader = PdfReader(file_path)
    documents = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()

        if not text or text.strip() == "":
            continue

        documents.append({
            "content": text,
            "metadata": {
                "page": i + 1,
                "source": file_path
            }
        })

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = []

    for doc in documents:
        splits = splitter.split_text(doc["content"])

        for i, chunk in enumerate(splits):
            chunks.append({
                "content": chunk,
                "metadata": {
                    **doc["metadata"],
                    "chunk_id": i
                }
            })

    return chunks


def get_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def create_vector_store(chunks, embedding_model):
    texts = [c["content"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    vectorstore = Chroma.from_texts(
        texts=texts,
        embedding=embedding_model,
        metadatas=metadatas,
        persist_directory="./chroma_db"
    )

    vectorstore.persist()
    return vectorstore


def load_vector_store(embedding_model):
    return Chroma(
        persist_directory="./chroma_db",
        embedding_function=embedding_model
    )


def query_vector_store(vectorstore, query, k=5):
    return vectorstore.similarity_search(query, k=k)