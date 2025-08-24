import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from langchain_ollama import ChatOllama
from langchain.schema import HumanMessage

# RAG Query function with embedding
def query_rag(question, collection_name="docs", persist_dir="chromadb_vectorstore"):

    embedding_function = OllamaEmbeddingFunction(
        url="http://localhost:11434/api/embeddings",
        model_name="nomic-embed-text"
    )

    # Load ChromaDB
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection(name=collection_name, embedding_function=embedding_function)

    # Retrieve relevant chunks
    results = collection.query(
        query_texts=[question],
        n_results=3  # Retrieve top 3 most similar chunks
    )

    retrieved_docs = results['documents'][0]
    context = "\n\n".join(retrieved_docs)
    print("Retrieved Context from vector store :\n", context[:20000], "...\n\n")

    # Initialize the ChatOllama model
    llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0,
    base_url="http://localhost:11434"   
    )

    prompt = f"""
    You are a helpful assistant. Answer the question based only on the following context:

    {context}

    Question: {question}
    Answer:
    """
    response = llm.invoke([HumanMessage(content=prompt)])
    print("RAG Response :\n", response.content.strip())

# Run the RAG query
if __name__ == "__main__":
    question = input("Enter your question: ")
    query_rag(question)