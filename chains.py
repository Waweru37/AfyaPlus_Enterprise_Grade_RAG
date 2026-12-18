# chains.py - a sequential chain and a router chain.
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from llm import build_llm, has_provider


def sequential_chain_example():
    """Two steps in order: normalise the query, then answer it."""
    llm = build_llm(temperature=0.0)
    normalise = ChatPromptTemplate.from_template(
        "Rewrite this patient message as one clear clinical operations question: {q}"
    ) | llm | StrOutputParser()
    answer = ChatPromptTemplate.from_template(
        "You are an AfyaPlus triage assistant. Answer safely and non-diagnostically: {q}"
    ) | llm | StrOutputParser()
    chain = normalise | (lambda text: {"q": text}) | answer
    return chain.invoke({"q": "my head hurts bad and i cant see well"})


def router_chain_example(query: str):
    """Route the query to one of three specialists, then handle it."""
    llm = build_llm(temperature=0.0)
    router = ChatPromptTemplate.from_template(
        "Classify into exactly one word: CLINICAL, LOGISTICS, or BILLING. Query: {q}"
    ) | llm | StrOutputParser()
    category = router.invoke({"q": query}).strip().upper()
    handled = ChatPromptTemplate.from_template(
        "You are the AfyaPlus {cat} desk. Respond in 2 sentences. Query: {q}"
    ) | llm | StrOutputParser()
    return category, handled.invoke({"cat": category, "q": query})


if __name__ == "__main__":
    if not has_provider():
        print("[offline] No provider key configured. Set one in .env.")
        raise SystemExit(0)

    print("=== Sequential chain ===")
    print(sequential_chain_example())
    print("\n=== Router chain ===")
    cat, ans = router_chain_example("When will the amoxicillin delivery arrive?")
    print(f"Routed to: {cat}")
    print(ans)
