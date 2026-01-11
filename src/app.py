from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.embedding import EmbeddingPipeline
from src.search import RAGSearch

# Example usage
# Load Document --> Build From Documents --> Vector Store --> RAG Search

if __name__ == "__main__":
    # docs = load_all_documents("data")
    store = FaissVectorStore("faiss_store")
    # store.build_from_documents(docs)
    store.load()
    # print(store.query("What is leave policy in india?", top_k=3))
    rag_search = RAGSearch()
    query = "holidays in 2026?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)