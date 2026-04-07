from utils import get_embedding_model, load_vector_store, query_vector_store

def main():
    embedding_model = get_embedding_model()
    vectorstore = load_vector_store(embedding_model)

    while True:
        query = input("\nAsk question (type exit): ")

        if query.lower() == "exit":
            break

        results = query_vector_store(vectorstore, query)

        for i, r in enumerate(results):
            print(f"\nResult {i+1}")
            print("Page:", r.metadata.get("page"))
            print(r.page_content[:300])


if __name__ == "__main__":
    main()