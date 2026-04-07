from utils import load_pdf, split_documents, get_embedding_model, create_vector_store

def main():
    pdf_path = "data/product_manual.pdf"

    print("Loading PDF...")
    docs = load_pdf(pdf_path)

    print("Splitting...")
    chunks = split_documents(docs)

    print("Total chunks:", len(chunks))

    embedding_model = get_embedding_model()

    print("Creating vector DB...")
    create_vector_store(chunks, embedding_model)

    print("✅ Done!")


if __name__ == "__main__":
    main()
    