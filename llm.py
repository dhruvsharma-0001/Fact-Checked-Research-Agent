"""LLM client supporting Google Gemini and Anthropic Claude, with a mock fallback.

Set GEMINI_API_KEY (or ANTHROPIC_API_KEY) in .env to use a real model. Without them,
MockLLM returns deterministic canned responses so you can verify the graph's wiring
and the critique -> revision loop for free, before spending API credits.
"""

import json
import os
import time

_llm_instance = None


class MockLLM:
    def __init__(self):
        self._critic_calls = 0

    def complete(self, prompt: str) -> str:
        if "Break the following question" in prompt:
            return json.dumps([
                "What is the current state of this topic?",
                "Who are the key players or sources involved?",
                "What are the main risks or open disagreements?",
            ])
        if "extract the key factual claim" in prompt:
            return json.dumps({
                "claim": "Mock claim generated from search results.",
                "source": "mock-source.example.com",
                "confidence": 0.8,
            })
        if "fact-checking critic" in prompt:
            self._critic_calls += 1
            if self._critic_calls == 1:
                return json.dumps([{
                    "sub_question_id": "sq_1",
                    "reason": "Only one weak mock source backs this claim.",
                }])
            return json.dumps([])
        if "Write a clear report" in prompt:
            return (
                "[MOCK REPORT] Placeholder — add a real API key (Groq, Gemini, Anthropic, or OpenAI) to "
                "generate an actual answer. The graph itself ran correctly: "
                "plan -> research -> critique -> (revision loop) -> "
                "research -> critique -> write."
            )
        return "{}"


def get_available_groq_models(api_key: str = None) -> list:
    """Dynamically query Groq /models API for valid active chat models."""
    import requests
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        return ["groq/compound-mini", "groq/compound", "qwen/qwen3.6-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "allam-2-7b"]
    try:
        url = "https://api.groq.com/openai/v1/models"
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        resp = requests.get(url, headers=headers, timeout=5)
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            chat_models = []
            for m in data:
                mid = m.get("id", "")
                if not any(bad in mid for bad in ["whisper", "guard", "orpheus"]):
                    chat_models.append(mid)
            preferred = ["groq/compound-mini", "groq/compound", "qwen/qwen3.6-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "allam-2-7b"]
            ordered = [p for p in preferred if p in chat_models] + [m for m in chat_models if m not in preferred]
            return ordered or ["groq/compound-mini", "groq/compound"]
    except Exception:
        pass
    return ["groq/compound-mini", "groq/compound", "qwen/qwen3.6-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "allam-2-7b"]


class GroqLLM:
    """Ultra-fast, free tier LLM provider using Groq Cloud."""
    def __init__(self, model: str = None, api_key: str = None):
        from groq import Groq
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("Groq API key is required. Get a free key at https://console.groq.com/keys")
        self.client = Groq(api_key=key)
        self.model = model or os.getenv("GROQ_MODEL", "groq/compound-mini")


    def complete(self, prompt: str) -> str:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                )
                return response.choices[0].message.content or ""
            except Exception as e:
                err_str = str(e).lower()
                if ("rate_limit" in err_str or "429" in err_str) and attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 3
                    print(f"[warning] Groq rate limit hit. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    print(f"[error] Groq API error: {e}")
                    raise e


class OpenAILLM:
    """OpenAI and OpenAI-compatible endpoints (OpenRouter, DeepSeek, Ollama)."""
    def __init__(self, model: str = None, api_key: str = None, base_url: str = None):
        from openai import OpenAI
        key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        base = base_url or os.getenv("OPENAI_BASE_URL")
        self.client = OpenAI(api_key=key, base_url=base) if base else OpenAI(api_key=key)
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def complete(self, prompt: str) -> str:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                )
                return response.choices[0].message.content or ""
            except Exception as e:
                err_str = str(e).lower()
                if ("rate_limit" in err_str or "429" in err_str) and attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 3
                    print(f"[warning] OpenAI rate limit hit. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    print(f"[error] OpenAI API error: {e}")
                    raise e


class GeminiLLM:
    def __init__(self, model: str = None, api_key: str = None):
        key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

        try:
            from google import genai
            self._client_type = "genai"
            self.client = genai.Client(api_key=key) if key else genai.Client()
        except ImportError:
            try:
                import google.generativeai as genai
                self._client_type = "generativeai"
                if key:
                    genai.configure(api_key=key)
                self.model_obj = genai.GenerativeModel(self.model)
            except ImportError:
                raise ImportError(
                    "Neither 'google-genai' nor 'google-generativeai' package is installed. "
                    "Please install 'google-genai' using: pip install google-genai"
                )

    def complete(self, prompt: str) -> str:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                if self._client_type == "genai":
                    response = self.client.models.generate_content(
                        model=self.model,
                        contents=prompt,
                    )
                    return response.text or ""
                else:
                    response = self.model_obj.generate_content(prompt)
                    return response.text or ""
            except Exception as e:
                err_str = str(e).lower()
                if ("resource_exhausted" in err_str or "429" in err_str or "quota" in err_str) and attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 5
                    print(f"[warning] Gemini quota/rate limit hit. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    print(f"[error] Gemini API error: {e}")
                    raise e


class AnthropicLLM:
    def __init__(self, model: str = None, api_key: str = None):
        from anthropic import Anthropic
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.client = Anthropic(api_key=key) if key else Anthropic()
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5")

    def complete(self, prompt: str) -> str:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=2048,
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.content[0].text
            except Exception as e:
                err_str = str(e).lower()
                if ("rate_limit" in err_str or "429" in err_str) and attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 3
                    print(f"[warning] Anthropic rate limit hit. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    print(f"[error] Anthropic API error: {e}")
                    raise e


def get_llm_client(provider: str = None, model: str = None, api_key: str = None, base_url: str = None, reset: bool = False):
    global _llm_instance
    if reset:
        _llm_instance = None

    if _llm_instance is not None and not provider and not model and not api_key:
        return _llm_instance

    prov = (provider or os.getenv("LLM_PROVIDER", "")).lower()
    groq_key = api_key or os.getenv("GROQ_API_KEY")
    gemini_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    anthropic_key = api_key or os.getenv("ANTHROPIC_API_KEY")
    openai_key = api_key or os.getenv("OPENAI_API_KEY")

    if prov == "mock":
        client = MockLLM()
    elif prov == "groq" or (not prov and groq_key):
        if not groq_key:
            print("[warning] LLM_PROVIDER is set to 'groq' but no GROQ_API_KEY found. Falling back to MockLLM.")
            client = MockLLM()
        else:
            client = GroqLLM(model=model, api_key=groq_key)
    elif prov == "openai" or (not prov and openai_key):
        if not openai_key:
            print("[warning] LLM_PROVIDER is set to 'openai' but no OPENAI_API_KEY found. Falling back to MockLLM.")
            client = MockLLM()
        else:
            client = OpenAILLM(model=model, api_key=openai_key, base_url=base_url)
    elif prov == "gemini" or (not prov and gemini_key):
        if not gemini_key:
            print("[warning] LLM_PROVIDER is set to 'gemini' but no GEMINI_API_KEY found. Falling back to MockLLM.")
            client = MockLLM()
        else:
            client = GeminiLLM(model=model, api_key=gemini_key)
    elif prov == "anthropic" or (not prov and anthropic_key):
        if not anthropic_key:
            print("[warning] LLM_PROVIDER is set to 'anthropic' but no ANTHROPIC_API_KEY found. Falling back to MockLLM.")
            client = MockLLM()
        else:
            client = AnthropicLLM(model=model, api_key=anthropic_key)
    else:
        print("[info] No API keys found — using MockLLM. Add a key (GROQ_API_KEY, GEMINI_API_KEY, etc.) to .env to go live.")
        client = MockLLM()

    _llm_instance = client
    return _llm_instance


def reset_llm_client():
    global _llm_instance
    _llm_instance = None



