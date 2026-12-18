# AfyaPlus Enterprise-Grade RAG-Powered Agent System (Week 2 Capstone)

## Overview

An audit-ready medical insurance, compliance, and clinical routing agent for AfyaPlus Health. Raw patient/staff inputs pass through Kenyan PII masking middleware, a LangGraph ReAct orchestration core with stateful conversation memory, typed `@tool` functions with defensive validation, a grounded **LlamaIndex** compliance knowledge vault (`knowledge/`), and a compliance de-masking output layer.

## Architecture

```text
Raw Input
  └─▶ Privacy-Masking Middleware (pii_masking.py — Kenya DPA 2019)
        [Masks +2547..., +2541..., 07..., 01..., and emails -> [PHONE_1], [EMAIL_2]]
        └─▶ LangGraph ReAct Agent (react_agent.py + MemorySaver stateful history)
              ├── Tool Space (tools.py): stock, escalation, booking, calculate_medication_volume, calculate_bmi
              └── Grounded LlamaIndex Knowledge Vault (rag.py):
                    SimpleDirectoryReader -> SentenceSplitter(256, 30) -> VectorStoreIndex -> afyaplus_knowledge_search
              └─▶ Compliance De-masking Output Layer (pii.demask)
                    [Re-injects original credentials only into final presented text]
```

## Project Structure

| File | Purpose |
|---|---|
| `llm.py` | LangChain `ChatOpenAI` builder (**DeepSeek V4.1 Flash** via Token Harbor, **NVIDIA Nemotron** via OpenRouter fallback) |
| `pii_masking.py` | Reversible Kenyan PII masking/de-masking middleware compliant with Kenya Data Protection Act (2019) |
| `rag.py` | Grounded LlamaIndex pipeline (`SimpleDirectoryReader` + `SentenceSplitter` + `VectorStoreIndex` + local L2 embeddings) exposed as `@tool afyaplus_knowledge_search` |
| `tools.py` | Typed `@tool` functions with docstrings and `try/except` validation (`check_clinic_stock`, `escalate_to_provider`, `book_appointment`, `calculate_medication_volume`, `calculate_bmi`) |
| `chains.py` | Sequential normalisation chain + specialist router chain |
| `memory_chat.py` | Multi-turn conversation history demonstration |
| `react_agent.py` | ReAct agent wired with `MemorySaver` checkpointer and `recursion_limit=8` |
| `main.py` | End-to-end pipeline: mask PII -> ReAct agent -> de-mask output |
| `knowledge/` | Local SOP manuals (`appointments.md`, `lockout_procedure.md`, `referral_policy.md`) |

## Token Management & Compliance Guardrails

- **Token Management:** Grounded LlamaIndex indexing uses deterministic local L2-normalised embeddings (`LocalClinicalEmbedding`, 0 embedding API cost); `SentenceSplitter(chunk_size=256, chunk_overlap=30)` keeps retrieved context concise; `build_llm()` caps completions at `max_tokens=350`; and `react_agent.py` enforces `recursion_limit=8`.
- **Kenya Data Protection Act (2019) Compliance:** Kenyan phone numbers (`+2547...`, `+2541...`, `07...`, `01...`) and email addresses are stripped before any prompt reaches external LLM APIs and re-injected strictly in the final local output layer.

## Setup & Run

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env    # Add TOKENHARBOR_API_KEY and/or OPENROUTER_API_KEY

python pii_masking.py     # Verify reversible Kenyan PII masking
python rag.py             # Test grounded LlamaIndex retrieval + citation
python main.py            # Run end-to-end RAG + PII + Clinical Math + Memory demo
```

## Verified Pipeline Output (`python main.py`)

```text
=== AfyaPlus Week 2 Capstone: Enterprise RAG-Powered Agent ===

[Scenario 1 - RAG + Stock Tool]
Q: Should a two-week dry cough with fever be escalated, and do we have amoxicillin in stock?
A: Escalation: Yes — per the Referral Policy, a persistent cough lasting more than 14 days
with fever requires a mandatory referral to respiratory clinical testing. Referrals are logged
under Queue Escalation and reviewed every 15 minutes.
Amoxicillin stock: 0 units — currently backordered.

[Scenario 2 - DPA 2019 PII Masking/De-Masking + Clinical Math + Booking]
[PII] Masked input -> Contact [EMAIL_3] or [PHONE_1] (alt [PHONE_2]). Calculate the medication
volume for a 20 kg child at 15 mg/kg with 50 mg/mL suspension, and confirm the appointment booking link for Kisumu.
A: Total dose: 300 mg (15 mg/kg x 20 kg) -> Volume to draw up: 6.00 mL at 50 mg/mL.
Kisumu appointment booking link: https://afyaplus.health/book?county=Kisumu
(Original contact details nurse.kenya@example.com, +254 712 345 678, 0110234567 restored locally by pii.demask())

[Scenario 3 - Stateful Multi-Turn Memory]
Q: What county did I just ask about, and what was the calculated volume in mL?
A: You asked about Kisumu county, and the calculated volume was 6.00 mL (300 mg total at 50 mg/mL).
```
