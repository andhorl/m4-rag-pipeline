from langchain_openai import OpenAIEmbeddings
import retrieval, vectorstore

if __name__ == "__main__":
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
    store = vectorstore.load_vectorstore(embeddings)
    qa_chain = retrieval.prepare_chain(store)

    print("\nReady\n")
    while True:
        query = input("> ")
        answer = retrieval.ask_question(qa_chain, query)
        print(f"\n{answer}\n")