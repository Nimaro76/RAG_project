"""One place where the LLM client is created.

Supports plain OpenAI and Azure OpenAI. The rest of the code calls get_client()
and does not care which one is configured, so moving a deployment from OpenAI
to Azure is an environment-variable change, not a code change.

OpenAI:
    OPENAI_API_KEY=sk-...

Azure OpenAI:
    AZURE_OPENAI_API_KEY=...
    AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
    AZURE_OPENAI_API_VERSION=2024-06-01   (optional)
Note that on Azure, the "model" name is your *deployment* name.
"""

from __future__ import annotations

import functools
import os


@functools.lru_cache(maxsize=1)
def get_client():
    try:
        import openai
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pip install openai") from exc

    if os.environ.get("AZURE_OPENAI_ENDPOINT"):
        return openai.AzureOpenAI(
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-06-01"),
        )

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "No LLM credentials found. Set OPENAI_API_KEY, or set "
            "GENERATION_BACKEND=echo to run without an LLM."
        )
    return openai.OpenAI()


def chat(
    messages: list[dict],
    model: str,
    temperature: float = 0.0,
    max_tokens: int = 700,
) -> str:
    """Single chat completion, returning just the text."""
    response = get_client().chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (response.choices[0].message.content or "").strip()
