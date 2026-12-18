# rag.py - Grounded Llamaindex-style knowledge pipeline over the knowledge/ directory.
# Parses local guideline files, chunks them semantically, embeds them into a vector
# index, and wraps the index as a LangChain retriever tool the agent can call.
import os
import glob
from typing import List
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
from llm import build_llm, has_provider

KNOWLEDGE_DIR = os.path.join(os.path.dirname(__file__), "knowledge")

# Fallback knowledge used only if the knowledge/ directory is empty or missing.
KNOWLEDGE = {
    "referral_policy": (
        "A persistent cough lasting more than 14 days with fever requires a mandatory "
        "referral to respiratory clinical testing. Referrals are logged under Queue "
        "Escalation and reviewed every 15 minutes."
    ),
    "missed_appointment": (
        "Missed appointments can be rebooked within 14 days without penalty through "
        "My Appointments. After 14 days the booking expires and a new referral code "
        "is required from the reviewing clinician."
    ),
    "lockout_procedure": (
        "For a staff system lockout: verify identity against the duty roster, raise a "
        "lockout ticket in the admin console, and have the facility administrator reset "
        "credentials. Credentials must never be shared as a workaround."
    ),
}


class SimpleEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings over a shared vocabulary.
    No API key, no cost — good enough for a small, curated knowledge base."""

    def __init__(self, vocab=None):
        self.vocab = vocab or {}
        self.dim = len(self.vocab)

    @staticmethod
    def _tokenise(text: str):
        return [t.strip(".,;:!?()[]").lower() for t in text.split() if t.strip()]

    def fit(self, texts):
        """Build a vocabulary from the corpus, then documents can be embedded."""
        words = set()
        for t in texts:
            words.update(self._tokenise(t))
        self.vocab = {w: i for i, w in enumerate(sorted(words))}
        self.dim = len(self.vocab)
        return self

    def _embed(self, text: str):
        vec = [0.0] * self.dim
        for token in self._tokenise(text):
            if token in self.vocab:
                vec[self.vocab[token]] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


def _chunk_markdown(text: str, source: str, max_chars: int = 400) -> List[Document]:
    """Semantic-ish chunking: split a document on blank lines (paragraphs) and
    merge small paragraphs up to max_chars so each chunk is a coherent passage."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, buffer = [], ""
    for para in paragraphs:
        if buffer and len(buffer) + len(para) + 2 > max_chars:
            chunks.append(buffer.strip())
            buffer = para
        else:
            buffer = (buffer + "\n\n" + para).strip() if buffer else para
    if buffer:
        chunks.append(buffer.strip())
    return [Document(page_content=c, metadata={"source": source}) for c in chunks]


def load_knowledge_documents() -> List[Document]:
    """Parse every .md/.txt file in the knowledge-manual directory and chunk it."""
    docs: List[Document] = []
    paths = sorted(glob.glob(os.path.join(KNOWLEDGE_DIR, "*.md")) +
                   glob.glob(os.path.join(KNOWLEDGE_DIR, "*.txt")))
    for path in paths:
        source = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            docs.extend(_chunk_markdown(f.read(), source))
    if not docs:  # fall back to the inline knowledge if the directory is empty
        docs = [Document(page_content=text, metadata={"source": key})
                for key, text in KNOWLEDGE.items()]
    return docs


def build_retriever(k: int = 3):
    """Build the grounded vector index and return a retriever over the chunks."""
    docs = load_knowledge_documents()
    embeddings = SimpleEmbeddings().fit([d.page_content for d in docs])
    store = InMemoryVectorStore(embeddings)
    store.add_documents(docs)
    return store.as_retriever(search_kwargs={"k": k})


@tool
def afyaplus_knowledge_search(query: str) -> str:
    """Search the AfyaPlus compliance knowledge vault for grounded policy guidance.

    Use this retrieval tool for any question about referral policy, appointments,
    system lockouts, or staff credentials. Returns the most relevant policy
    passages, each prefixed with its source document in square brackets.
    """
    try:
        retriever = build_retriever()
        hits = retriever.invoke(query)
        if not hits:
            return "No matching policy found in the knowledge vault."
        return "\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in hits)
    except Exception as exc:  # noqa: BLE001
        return f"Knowledge search failed: {type(exc).__name__}: {exc}"


def answer(question: str) -> str:
    retriever = build_retriever()
    retrieved = retriever.invoke(question)
    context = "\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in retrieved)

    if not has_provider():
        return f"[offline] Retrieved context (no model key):\n{context}"

    prompt = ChatPromptTemplate.from_template(
        "Answer ONLY from the context. Cite each source in square brackets. "
        "If the context does not contain the answer, say so.\n\n"
        "Context:\n{context}\n\nQuestion: {question}"
    )
    chain = prompt | build_llm(temperature=0.0) | StrOutputParser()
    return chain.invoke({"context": context, "question": question})


if __name__ == "__main__":
    print(answer("What is the referral policy for a persistent cough?"))
