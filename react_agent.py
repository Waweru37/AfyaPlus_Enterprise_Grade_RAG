# react_agent.py - a ReAct agent that thinks, selects a tool, observes, and answers.
# Includes stateful conversation memory so context is tracked across multi-turn interactions.
import sys
from typing import Dict, List
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from llm import build_llm, has_provider
from tools import TOOLS
from rag import afyaplus_knowledge_search

SYSTEM = (
    "You are the AfyaPlus operations agent. Use the tools to answer. "
    "Never diagnose. Escalate emergencies. If the tools cannot answer, say so plainly."
)

# The agent's tool space: functional tools + the grounded knowledge retriever tool.
AGENT_TOOLS = TOOLS + [afyaplus_knowledge_search]

# In-memory conversation store: session_id -> list of messages.
_CONVERSATIONS: Dict[str, List] = {}
_checkpointer = MemorySaver()


def _get_history(session_id: str) -> List:
    return _CONVERSATIONS.setdefault(session_id, [])


def build_agent(session_id: str = "default"):
    model = build_llm(temperature=0.0)
    return create_react_agent(model, AGENT_TOOLS, prompt=SYSTEM, checkpointer=_checkpointer)


def ask(question: str, session_id: str = "default") -> str:
    agent = build_agent(session_id)
    history = _get_history(session_id)
    # Append the new user turn to history.
    history.append(HumanMessage(content=question))
    config = {"configurable": {"thread_id": session_id}, "recursion_limit": 8}
    result = agent.invoke(
        {"messages": history},
        config,
    )
    # Persist updated history (assistant replies already in result messages).
    _CONVERSATIONS[session_id] = result["messages"]
    return result["messages"][-1].content


def main():
    if not has_provider():
        print("[offline] No provider key configured. Set one in .env.")
        return
    question = " ".join(sys.argv[1:]) or (
        "Do we have amoxicillin in stock, and should a chest-pain case be escalated?"
    )
    print(f"Q: {question}\n")
    print(ask(question, session_id="demo"))


if __name__ == "__main__":
    main()
