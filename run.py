
from pathlib import Path

from app.services.ingestion import load_file, chunk_documents
from app.rag.vectorstore import add_documents

# Step 1: Load the knowledge base
docs = load_file(Path("data/sample_kb/company_it_handbook.md"))

print(f"Loaded documents: {len(docs)}")

# Step 2: Split documents into chunks
chunks = chunk_documents(docs)

print(f"Total chunks: {len(chunks)}")

# Step 3: Store chunks in Pinecone
print("\nGenerating embeddings and storing in Pinecone...")

ids = add_documents(chunks)

print(f"\nSuccessfully stored {len(ids)} vectors in Pinecone!")

print("Inserted vector IDs:")
for vector_id in ids:
    print(vector_id)
