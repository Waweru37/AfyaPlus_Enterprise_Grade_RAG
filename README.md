# AfyaPlus AI Capstone — Week 2
## Enterprise-Grade RAG-Powered Agent System

A self-contained capstone consolidating Week 2: LangChain orchestration, message
history, chains, custom tools with defensive validation, a ReAct agent with
stateful memory, Retrieval-Augmented Generation over a knowledge-manual directory,
and PII masking/de-masking middleware compliant with the Kenya Data Protection Act
(2019).

This project assembles an orchestrated, tool-using, document-grounded agent with
enterprise safety: raw input flows through PII masking, a LangChain orchestration
core, a functional tool space, and a grounded knowledge pipeline to a final
de-masked answer.

### What's inside

| File | Purpose |
|------|---------|
| `llm.py` | Builds a LangChain `ChatOpenAI` for Token Harbor/OpenRouter |
| `tools.py` | Custom AfyaPlus tools: stock, appointments, escalation **+ clinical-math tools** (`calculate_medication_volume`, `calculate_bmi`) with try-except validation |
| `chains.py` | Sequential chain + router chain (Lab 3–4) |
| `memory_chat.py` | Chat history / agent memory (Lab 2, Lab 7) |
| `react_agent.py` | ReAct agent with stateful conversation memory (Lab 5–6) |
| `rag.py` | Grounded knowledge pipeline: parses/chunks the `knowledge/` directory, embeds it, and exposes the index as the `afyaplus_knowledge_search` retriever tool, with citations |
| `pii_masking.py` | Kenyan PII masking / de-masking middleware (DPA 2019) |
| `main.py` | Full pipeline: mask PII -> agent -> de-mask output |
| `knowledge/` | Guideline manuals (referral, appointments, lockout) parsed into the vector index |

### Setup

```bash
cd capstone-week2
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # paste your keys
```

### Run

```bash
python memory_chat.py
python react_agent.py "How much amoxicillin is in stock? Should I escalate?"
python rag.py "What is the referral policy for a persistent cough?"
python main.py              # demonstrates PII masking + de-masking
```

### Architecture (per the capstone notes)

Raw input -> **PII masking middleware** (flags Kenyan phone/email, swaps for tokens)
-> **LangChain orchestration core** (ReAct agent + message history memory)
-> **Functional tool space** (clinical stock/escalation/appointment tools with try-except)
-> **Grounded knowledge pipeline** (knowledge-manual directory, semantic chunking, citations)
-> **Compliance de-masking output layer** (re-injects original credentials before presentation)

### Compliance

- PII (phone numbers, emails) is masked before any data reaches the model.
- Original credentials are re-injected only into the final presented output.
- Aligns with the Kenya Data Protection Act (2019) data-minimisation principle.

### Provider

**Token Harbor (DeepSeek V4.1 Flash)** to avoid rate limits; falls back to
**OpenRouter**. See `llm.py`.