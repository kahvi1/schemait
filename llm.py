import json
import re

import numpy
import requests
from jsonschema import Draft202012Validator

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "gemma4:26b"
THINK = False
NUM_CTX = 16384
NUM_PREDICT = 2048
# tokens kept free for what Ollama's chat template adds around the two messages
TEMPLATE_MARGIN = 64


def check_prompt(system, user):
    """
    Raise ValueError unless the prompt is certain to fit in the context window.

    Ollama cuts a prompt that is too long without an error, and a sheet with rows cut off
    would give a card with years missing. There is no tokenizer here, so the check uses a
    bound that always holds: a token is at least one byte, so a prompt of n bytes has at
    most n tokens. For a sheet of digits and commas the bound is close to the real count.
    """
    room = NUM_CTX - NUM_PREDICT - TEMPLATE_MARGIN
    size = len(system.encode()) + len(user.encode())
    if size > room:
        raise ValueError(
            f"the input is too large for the model: {size} bytes, and only {room} tokens "
            f"are free (NUM_CTX {NUM_CTX} minus NUM_PREDICT {NUM_PREDICT}); "
            "it would be cut off, so it is not sent"
        )


def chat(system, user):
    """Send one request to Gemma through Ollama and return the answer text."""
    check_prompt(system, user)
    body = {
        "model": CHAT_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "think": THINK,
        "options": {
            "temperature": 0,
            "num_ctx": NUM_CTX,
            "num_predict": NUM_PREDICT,
        },
    }
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=1800)
    r.raise_for_status()
    reply = r.json()
    if reply.get("done_reason") == "length":
        raise RuntimeError(
            f"the answer hit NUM_PREDICT = {NUM_PREDICT} tokens and was cut off"
        )
    return reply["message"]["content"].strip()


def parse_json(text):
    """Cut the JSON object out of an answer such as ```json {...}```"""
    m = re.search(r"\{.*\}", text, re.S)
    if m is None:
        raise ValueError("the answer contains no JSON object")
    return json.loads(m.group(0))


def chat_json(system, user, schema, retries=1):
    """Ask for JSON, check it against `schema`, retry with the problems listed."""
    validator = Draft202012Validator(schema)
    base = (
        f"{user}\n\n"
        "The answer must be one JSON object that follows this JSON schema:\n"
        f"{json.dumps(schema)}"
    )
    prompt = base
    problems = []
    for _ in range(retries + 1):
        text = chat(system, prompt)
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


def check_ollama():
    """Raise RuntimeError if Ollama is not reachable or a model is missing."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
        r.raise_for_status()
    except requests.exceptions.RequestException:
        raise RuntimeError(
            f"Ollama is not reachable at {OLLAMA_URL}. Start it with `ollama serve`."
        ) from None
    installed = {m["name"] for m in r.json()["models"]}
    missing = [
        m
        for m in (CHAT_MODEL, EMBED_MODEL)
        if m not in installed and f"{m}:latest" not in installed
    ]
    if missing:
        raise RuntimeError(
            f"Missing Ollama models: {missing}. Run `ollama pull <model>` for each."
        )
