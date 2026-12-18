# main.py - run the full Week 2 capstone: RAG-grounded ReAct agent with PII masking.
# Pipeline: mask Kenyan PII -> LangChain ReAct agent (tools + RAG + memory) -> de-mask output.
from llm import has_provider
from rag import build_retriever, KNOWLEDGE
from react_agent import ask as ask_agent
from pii_masking import pii


def run(question: str, session_id: str = "demo") -> str:
    """Full pipeline: mask PII -> agent -> de-mask output."""
    # ---- Privacy-Masking Middleware (Kenya Data Protection Act 2019) ----
    had_pii = pii.has_pii(question)
    masked_question = pii.mask(question)
    if had_pii:
        print(f"[PII] Masked { 'phone/email' } before sending to model.\n")

    # ---- Agent (tools + RAG + memory) ----
    masked_answer = ask_agent(masked_question, session_id=session_id)

    # ---- Compliance De-masking Output Layer ----
    final_answer = pii.demask(masked_answer)
    return final_answer


def main():
    print("=== AfyaPlus Week 2 Capstone: RAG-powered ReAct agent ===")
    print(f"Knowledge base: {len(KNOWLEDGE)} documents\n")

    if not has_provider():
        print("[offline] No provider key configured. Set one in .env.\n")
        retriever = build_retriever()
        for d in retriever.invoke("referral policy for persistent cough"):
            print(f"  [{d.metadata['source']}] {d.page_content[:80]}...")
        return

    # Scenario 1: plain clinical question
    question1 = "Should a two-week dry cough with fever be escalated, and do we have amoxicillin?"
    print(f"Q: {question1}\n")
    print(run(question1))
    print("\n" + "-" * 60 + "\n")

    # Scenario 2: question containing Kenyan PII (demonstrates masking/de-masking)
    question2 = ("Call the patient at 0712345678 or email nurse.kenya@example.com. "
                 "Should a chest-pain case be escalated?")
    print(f"Q: {question2}\n")
    print(run(question2, session_id="demo2"))


if __name__ == "__main__":
    main()
