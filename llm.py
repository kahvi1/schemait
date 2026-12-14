"""
The two models: Claude (Anthropic API) reads sheets and judges, bge-m3 (local, through Ollama)
turns text into vectors.

Claude needs credentials, which the SDK finds by itself: an `ant auth login` profile or the
ANTHROPIC_API_KEY environment variable. What is sent to Claude leaves this machine: the file
name, the sheet name and every value of the sheet.
"""

import json
import re

import anthropic
import numpy
import requests
from jsonschema import Draft202012Validator

CHAT_MODEL = "claude-sonnet-5-5"
# how much Claude thinks before it answers: low, medium, high, xhigh or max (the model's own
# default is high). This model rejects `thinking: disabled` and any `temperature` other than
# its default, so neither is sent.
EFFORT = "medium"
# upper limit for thinking and answer together, far more than a schema card needs
MAX_TOKENS = 16000
# If Claude's safety classifiers decline a request, the API runs it again on the model
# Anthropic recommends for that case, inside the same call (a beta feature).
FALLBACK_BETA = "server-side-fallback-2026-07-01"
NO_CREDENTIALS = (
    "No valid Claude credentials. Run `ant auth login`, or set ANTHROPIC_API_KEY."
)

_client = None


def client():
    """The Anthropic client, created at the first call so importing llm needs no credentials."""
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def chat(system, user, schema=None):
    """
    Send one request to Claude and return the answer text.

    Args:
        system: the system prompt
        user: the user message
        schema: a JSON schema; if given, the API only lets Claude answer with JSON that follows
            it (structured outputs). Every object in it needs "additionalProperties": false.
    """
    output_config: dict = {"effort": EFFORT}
    if schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    try:
        reply = client().beta.messages.create(
            model=CHAT_MODEL,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user}],
            thinking={"type": "adaptive"},
            output_config=output_config,
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
    except anthropic.BadRequestError as e:
        # the request itself is wrong, e.g. a sheet larger than the context window
        raise ValueError(f"Claude rejected the request: {e.message}") from None
    except anthropic.AuthenticationError:
        raise RuntimeError(NO_CREDENTIALS) from None
    except anthropic.RateLimitError:
        raise RuntimeError(
            "Claude: still rate limited after the SDK's retries"
        ) from None
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"Claude API error {e.status_code}: {e.message}") from None
    except anthropic.APIConnectionError:
        raise RuntimeError("Claude API is not reachable (network)") from None
    if reply.stop_reason == "refusal":
        raise RuntimeError("Claude declined to answer this request")
    if reply.stop_reason == "max_tokens":
        raise RuntimeError(
            f"the answer hit MAX_TOKENS = {MAX_TOKENS} tokens and was cut off"
        )
    # the answer is a list of blocks (thinking, text); only the text blocks are the answer
    return "".join(b.text for b in reply.content if b.type == "text").strip()


def parse_json(text):
    """Cut the JSON object out of an answer such as ```json {...}```"""
    m = re.search(r"\{.*\}", text, re.S)
    if m is None:
        raise ValueError("the answer contains no JSON object")
    return json.loads(m.group(0))


def chat_json(system, user, schema, retries=1):
    """
    Ask for JSON that follows `schema`, check it, retry with the problems listed.

    The API already holds Claude to the schema, so the check rarely fails; it stays because a
    card is never stored unvalidated, whatever produced it.
    """
    validator = Draft202012Validator(schema)
    base = user
    prompt = base
    problems = []
    for _ in range(retries + 1):
        text = chat(system, prompt, schema)
        try:
            obj = parse_json(text)
        except ValueError as e:
            problems = [str(e)]
        else:
            problems = [
                # this is a list comprehension
                f"{'/'.join(map(str, e.path)) or '(root)'}: {e.message}"
                for e in validator.iter_errors(obj)
            ]
            if not problems:
                return obj
        prompt = (
            f"{base}\n\n"
            f"Your previous answer was:\n{text}\n\n"
            "It has these problems:\n- "
            + "\n- ".join(problems)
            + "\nAnswer again with the corrected JSON object only."
        )
    raise ValueError(f"no valid answer after {retries + 1} attempts: {problems}")


OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "bge-m3"
EMBED_DIM = 1024


def embed(texts):
    """Turn each text into a vector of EMBED_DIM numbers with bge-m3"""
    r = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=600,
    )
    r.raise_for_status()
    vectors = numpy.array(r.json()["embeddings"], dtype=numpy.float32)
    if vectors.shape != (len(texts), EMBED_DIM):
        raise RuntimeError(
            f"expected {len(texts)} vectors of {EMBED_DIM} numbers, got shape {vectors.shape}"
        )
    return vectors


def check_claude():
    """Raise RuntimeError unless Claude answers with these credentials and knows CHAT_MODEL."""
    try:
        client().models.retrieve(CHAT_MODEL)  # a lookup; no tokens are used
    except (TypeError, anthropic.AuthenticationError):
        # without any credentials the SDK raises TypeError before it sends anything
        raise RuntimeError(NO_CREDENTIALS) from None
    except anthropic.NotFoundError:
        raise RuntimeError(f"Claude does not know the model {CHAT_MODEL!r}.") from None
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"Claude API error {e.status_code}: {e.message}") from None
    except anthropic.APIConnectionError:
        raise RuntimeError("Claude API is not reachable (network)") from None


def check_ollama():
    """Raise RuntimeError if Ollama is not reachable or the embedding model is missing."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
        r.raise_for_status()
    except requests.exceptions.RequestException:
        raise RuntimeError(
            f"Ollama is not reachable at {OLLAMA_URL}. Start it with `ollama serve` "
            f"(it is only needed for the embedding model {EMBED_MODEL})."
        ) from None
    installed = {m["name"] for m in r.json()["models"]}
    if EMBED_MODEL not in installed and f"{EMBED_MODEL}:latest" not in installed:
        raise RuntimeError(
            f"Missing Ollama model: {EMBED_MODEL}. Run `ollama pull {EMBED_MODEL}`."
        )


def check_models():
    """Raise RuntimeError unless both models can be used: Claude, and bge-m3 in Ollama."""
    check_claude()
    check_ollama()
