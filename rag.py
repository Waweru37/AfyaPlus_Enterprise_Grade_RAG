# rag.py - Grounded LlamaIndex knowledge pipeline over the knowledge/ directory.
# Parses local guideline manuals with SimpleDirectoryReader, segments semantically
# using SentenceSplitter, embeds into a LlamaIndex VectorStoreIndex, and wraps
# the retriever as a LangChain @tool with source citations.
import hashlib
import math
import os
import re
from typing import List
from langchain_core.tools import tool
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llm import build_llm, has_provider

KNOWLEDGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge")


class LocalClinicalEmbedding(BaseEmbedding):
    """Deterministic local L2-normalised hashed bag-of-words embedding for LlamaIndex.
    Zero API cost and works fully offline while supporting semantic overlap retrieval."""

    dim: int = 512

    @staticmethod
    def _tokens(text: str) -> List[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]
        return words + bigrams

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for tok in self._tokens(text):
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
            idx = int.from_bytes(digest, "little") % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._embed(query)

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._embed(text)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._embed(query)

    async def _aget_text_embedding(self, text: str) -> List[float]:
        return self._embed(text)


_INDEX_CACHE = None


def build_llamaindex_retriever(k: int = 3):
    """Load knowledge/ manuals via SimpleDirectoryReader, split semantically, and index."""
    global _INDEX_CACHE
    if _INDEX_CACHE is None:
        reader = SimpleDirectoryReader(KNOWLEDGE_DIR, required_exts=[".md", ".txt"])
        documents = reader.load_data()
        splitter = SentenceSplitter(chunk_size=256, chunk_overlap=30)
        nodes = splitter.get_nodes_from_documents(documents)
        embed_model = LocalClinicalEmbedding()
        _INDEX_CACHE = VectorStoreIndex(nodes, embed_model=embed_model)
    return _INDEX_CACHE.as_retriever(similarity_top_k=k)


@tool
def afyaplus_knowledge_search(query: str) -> str:
    """Search the AfyaPlus LlamaIndex compliance knowledge vault for grounded policy guidance.

    Use this retrieval tool for any question about referral policy, missed appointments,
    system lockouts, or staff credentials. Returns relevant policy passages prefixed
    with their source filename in square brackets.
    """
    try:
        retriever = build_llamaindex_retriever(k=3)
        nodes = retriever.retrieve(query)
        if not nodes:
            return "No matching policy found in the knowledge vault."
        out = []
        for node in nodes:
            fname = os.path.splitext(node.metadata.get("file_name", "policy"))[0]
            out.append(f"[{fname}] {node.get_content().strip()}")
        return "\n".join(out)
    except Exception as exc:  # noqa: BLE001
        return f"Knowledge search failed: {type(exc).__name__}: {exc}"


def answer(question: str) -> str:
    retriever = build_llamaindex_retriever(k=3)
    nodes = retriever.retrieve(question)
    context = "\n".join(
        f"[{os.path.splitext(n.metadata.get('file_name', 'policy'))[0]}] {n.get_content().strip()}"
        for n in nodes
    )
    if not has_provider():
        return f"[offline] Retrieved LlamaIndex context:\n{context}"

    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    prompt = ChatPromptTemplate.from_template(
        "Answer ONLY from the context. Cite each source in square brackets. "
        "If the context does not contain the answer, say so.\n\n"
        "Context:\n{context}\n\nQuestion: {question}"
    )
    chain = prompt | build_llm(temperature=0.0) | StrOutputParser()
    return chain.invoke({"context": context, "question": question})


if __name__ == "__main__":
    print(answer("What is the referral policy for a persistent cough?"))
