# main.py - Enterprise-Grade RAG-Powered Agent System (Week 2 Capstone).
# Pipeline: Kenyan PII masking -> LangChain ReAct agent (tools + LlamaIndex RAG + memory) -> PII de-masking.
from llm import has_provider
from rag import build_llamaindex_retriever
from react_agent import ask as ask_agent
from pii_masking import pii


def run(question: str, session_id: str = "demo") -> str:
    """Full pipeline: mask Kenyan PII -> ReAct agent -> de-mask output."""
    had_pii = pii.has_pii(question)
    masked_question = pii.mask(question)
    if had_pii:
        print(f"[PII] Masked input -> {masked_question}")

    masked_answer = ask_agent(masked_question, session_id=session_id)
    return pii.demask(masked_answer)


def main():
    print("=== AfyaPlus Week 2 Capstone: Enterprise RAG-Powered Agent ===")

    if not has_provider():
        print("[offline] No provider key configured. Testing LlamaIndex retriever offline:")
        retriever = build_llamaindex_retriever()
        for n in retriever.retrieve("referral policy for persistent cough"):
            print(f"  [{n.metadata.get('file_name')}] {n.get_content()[:90]}...")
        return

    # Scenario 1: Grounded RAG + pharmacy stock check
    q1 = "Should a two-week dry cough with fever be escalated, and do we have amoxicillin in stock?"
    print(f"\n[Scenario 1 - RAG + Stock Tool]\nQ: {q1}\n")
    print("A:", run(q1, session_id="s1"))

    # Scenario 2: Kenyan PII masking -> agent -> reversible de-masking + clinical math tool
    q2 = (
        "Contact nurse.kenya@example.com or +254 712 345 678 (alt 0110234567). "
        "Calculate the medication volume for a 20 kg child at 15 mg/kg with 50 mg/mL suspension, "
        "and confirm the appointment booking link for Kisumu."
    )
    print(f"\n[Scenario 2 - DPA 2019 PII Masking/De-Masking + Clinical Math + Booking]\nQ: {q2}\n")
    print("A:", run(q2, session_id="s2"))

    # Scenario 3: Stateful conversation memory follow-up on session s2
    q3 = "What county did I just ask about, and what was the calculated volume in mL?"
    print(f"\n[Scenario 3 - Stateful Multi-Turn Memory]\nQ: {q3}\n")
    print("A:", run(q3, session_id="s2"))


if __name__ == "__main__":
    main()
