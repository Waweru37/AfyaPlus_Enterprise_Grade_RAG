# llm.py - LangChain chat model builder.
# Prefers Token Harbor (DeepSeek V4.1 Flash); falls back to OpenRouter (NVIDIA Nemotron).
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()


def build_llm(temperature: float = 0.0):
    """Return a ChatOpenAI bound to the best configured OpenAI-compatible provider."""
    th_key = os.getenv("TOKENHARBOR_API_KEY", "").strip()
    if th_key:
        return ChatOpenAI(
            model=os.getenv("TOKENHARBOR_MODEL", "deepseek-v4.1-flash:free"),
            temperature=temperature,
            max_tokens=350,
            base_url=os.getenv("TOKENHARBOR_BASE_URL", "https://tokenharbor.ai/v1"),
            openai_api_key=th_key,
        )

    or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if or_key:
        return ChatOpenAI(
            model=os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free"),
            temperature=temperature,
            max_tokens=350,
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            openai_api_key=or_key,
        )

    raise SystemExit("No provider key found. Set TOKENHARBOR_API_KEY or OPENROUTER_API_KEY in .env.")


def has_provider() -> bool:
    return bool(os.getenv("TOKENHARBOR_API_KEY") or os.getenv("OPENROUTER_API_KEY"))
