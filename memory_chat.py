# memory_chat.py - chat history and agent memory in one file.
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from llm import build_llm, has_provider

SYSTEM = SystemMessage(content=(
    "You are the AfyaPlus assistant. Remember the patient across turns. "
    "Never diagnose; route clinical questions to a provider."
))


def main():
    if not has_provider():
        print("[offline] No provider key configured. Set one in .env.")
        return

    llm = build_llm(temperature=0.2)
    history = [SYSTEM,
               HumanMessage(content="Hi, my name is Amina and I live in Kisumu.")]

    for turn in ["Do you remember my name?", "Which county did I mention?"]:
        history.append(HumanMessage(content=turn))
        reply = llm.invoke(history)
        history.append(AIMessage(content=reply.content))
        print(f"USER: {turn}")
        print(f"AI:   {reply.content}\n")


if __name__ == "__main__":
    main()
