from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import torch
from transformers import AutoTokenizer, AutoModel
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from langchain_groq import ChatGroq
load_dotenv()
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 4
COLLECTION = "pdf_chunks"
QDRANT_URL = "http://localhost:6333"

# ---- 1. Load the embedding model ----
model_name = "sentence-transformers/all-MiniLM-L6-v2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
embedding_model = AutoModel.from_pretrained(model_name)
embedding_model.eval()


# ---- 2. Create custom embeddings ----
class MyEmbeddings(Embeddings):

    def _embed(self, texts):
        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )

        with torch.no_grad():
            outputs = embedding_model(**inputs)

            token_embeddings = outputs.last_hidden_state
            attention_mask = inputs["attention_mask"].unsqueeze(-1)

            embeddings = (token_embeddings * attention_mask).sum(1)
            embeddings = embeddings / attention_mask.sum(1).clamp(min=1e-9)

            embeddings = torch.nn.functional.normalize(
                embeddings,
                p=2,
                dim=1
            )

        return embeddings.cpu().tolist()

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, text):
        return self._embed([text])[0]


embeddings = MyEmbeddings()

# ---- 3. Initialize Groq LLM ----
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# ---- 4. Load the PDF ----
def load_pdf(path):
    reader = PdfReader(path)
    pages = []

    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append((number, text))

    return pages


# ---- 5. Split into chunks ----
def make_chunks(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = []

    for number, text in pages:
        for piece in splitter.split_text(text):
            chunks.append({
                "page": number,
                "text": piece
            })

    return chunks


# ---- 6. Embed and store in Qdrant ----
def store_chunks(chunks):
    return QdrantVectorStore.from_texts(
        texts=[chunk["text"] for chunk in chunks],
        metadatas=[{"page": chunk["page"]} for chunk in chunks],
        embedding=embeddings,
        url=QDRANT_URL,
        collection_name=COLLECTION,
        force_recreate=True
    )


# ---- 7. Retrieve top-k chunks ----
def retrieve(store, question):
    return store.similarity_search_with_score(
        question,
        k=TOP_K
    )


# ---- 8. Generate the answer ----
def generate_answer(question, hits):

    context = "\n\n".join(
        f"[Page {doc.metadata['page']}] {doc.page_content}"
        for doc, score in hits
    )

    system = (
        "Answer the question using only the provided context. "
        "Mention the page number. "
        "If the answer is not available in the context, "
        "say that the information is not available in the document."
    )

    user = f"Context:\n{context}\n\nQuestion: {question}"

    reply = llm.invoke([
        ("system", system),
        ("human", user)
    ])

    return reply.content


# ---- 9. Main program ----
path = input("Enter the PDF path: ").strip().strip("\"'")

pages = load_pdf(path)
chunks = make_chunks(pages)

if not chunks:
    print("No text found. This PDF may contain scanned images.")
    raise SystemExit

store = store_chunks(chunks)

print(f"Stored {len(chunks)} chunks from {len(pages)} pages.")

while True:

    question = input("\nAsk a question (or type exit): ").strip()

    if question.lower() == "exit":
        break

    if not question:
        continue

    hits = retrieve(store, question)

    print("\nRetrieved chunks:")

    for doc, score in hits:
        preview = doc.page_content[:80].replace("\n", " ")
        print(
            f"Score: {score:.2f} | "
            f"Page: {doc.metadata['page']} | {preview}"
        )

    print("\nAnswer:", generate_answer(question, hits))
