from docling.document_converter import DocumentConverter
from langchain.text_splitter import RecursiveCharacterTextSplitter
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
import chromadb
import os
import warnings

# Suppress pin_memory UserWarnings
warnings.filterwarnings(
    "ignore",
    message=".*pin_memory.*",
    category=UserWarning
)

# Convert documents to Markdown
def convert_documents(input_dir="docs", output_dir="processed_md"):
    converter = DocumentConverter()
    os.makedirs(output_dir, exist_ok=True)

    md_texts = []

    for filename in os.listdir(input_dir):
        if filename.lower().endswith(('.pdf', '.docx')):
            filepath = os.path.join(input_dir, filename)
            print(f"Converting {filename} to Markdown...")
            result = converter.convert(filepath)
            md_text = result.document.export_to_markdown()

            # Save to file (optional)
            md_filename = f"{os.path.splitext(filename)[0]}.md"
            with open(os.path.join(output_dir, md_filename), "w", encoding="utf-8") as f:
                f.write(md_text)

            md_texts.append(md_text)

    return md_texts

# Split text into chunks
def split_text(md_texts, chunk_size=512, chunk_overlap=64):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    chunks = []
    for text in md_texts:
        chunks.extend(splitter.split_text(text))
    return chunks

# Load chunks to ChromaDB vector store
def create_vector_store(chunks, collection_name="docs", persist_dir="chromadb_vectorstore"):
    # Use OllamaEmbeddingFunction with nomic-embed-text
    embedding_function = OllamaEmbeddingFunction(
        url="http://localhost:11434/api/embeddings",
        model_name="nomic-embed-text"
    )

    # Initialize Chroma client
    client = chromadb.PersistentClient(path=persist_dir)

    # Get or create collection
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_function
    )

    # Generate unique IDs for each chunk
    ids = [f"chunk_{i}" for i in range(len(chunks))]

    # Add chunks to collection
    collection.add(
        ids=ids,
        documents=chunks
    )

    print(f"Added {len(chunks)} chunks to vector store.")
    return collection

# Ingestion pipeline
def main():
    print("Starting document ingestion...")

    # Step 1: Convert docs to Markdown
    md_texts = convert_documents(input_dir="docs")

    if not md_texts:
        print("No documents found or converted.")
        return

    # Step 2: Split into chunks
    chunks = split_text(md_texts)

    # Step 3: Create vector store
    create_vector_store(chunks)

    print("Ingestion complete!")

# Run ingestion process
if __name__ == "__main__":
    main()