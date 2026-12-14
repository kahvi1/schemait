import os
from types import SimpleNamespace

import anthropic
import numpy
import pytest
import requests

import llm

# ctx = input_loader.file_context(Path("data_dummy/dummy_stunting_provinsi.xlsx"))
# print("ctx is: ", "\n", ctx)
# print("---")
# print(llm.chat("Describe this data file in one Indonesian sentence.", ctx))


def test_parse_json_fenced():
    text = 'Berikut kartunya:\n\n```json\n{\n  "nama_dataset": "Prevalensi Stunting",\n  "tahun": [2023, 2024]\n}\n```'
    assert llm.parse_json(text) == {
        "nama_dataset": "Prevalensi Stunting",
        "tahun": [2023, 2024],
    }


def test_parse_json_no_object():
    with pytest.raises(ValueError):
        llm.parse_json("Maaf, saya tidak bisa.")


def test_parse_json_broken_object():
    with pytest.raises(ValueError):
        llm.parse_json("{'tahun': [2023, 2024]}")


def model_available(name):
    """True if Ollama answers and has the model `name` installed."""
    try:
        r = requests.get(f"{llm.OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
    except requests.exceptions.RequestException:
        return False
    names = {m["name"] for m in r.json()["models"]}
    return name in names or f"{name}:latest" in names


def claude_available():
    """True if Claude answers with the credentials on this machine."""
    try:
        llm.check_claude()
    except RuntimeError:
        return False
    return True


def cosine(a, b):
    return float(a @ b / (numpy.linalg.norm(a) * numpy.linalg.norm(b)))


def test_embed_real():
    if os.environ.get("SCHEMAIT_REAL") != "1":
        pytest.skip("real-model test, run it with: SCHEMAIT_REAL=1 pytest")
    if not model_available(llm.EMBED_MODEL):
        pytest.skip(f"Ollama is not running or {llm.EMBED_MODEL} is not installed")
    v = llm.embed(
        [
            "Prevalensi Stunting Balita. Persentase balita dengan tinggi badan menurut umur di bawah standar.",
            "Balita Pendek (Stunting). Proporsi anak di bawah lima tahun yang tingginya kurang dari standar umurnya.",
            "Jumlah Kendaraan Bermotor. Banyaknya kendaraan bermotor yang terdaftar.",
        ]
    )
    print(cosine(v[0], v[1]), cosine(v[0], v[2]))
    assert v.shape == (3, 1024)
    assert cosine(v[0], v[1]) > cosine(v[0], v[2])


SCHEMA = {
    "type": "object",
    "properties": {
        "disagregasi": {"enum": ["Nasional", "Provinsi", "Kabupaten/Kota"]},
        "tahun": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["disagregasi", "tahun"],
}
GOOD = '{"disagregasi": "Provinsi", "tahun": [2023, 2024]}'
BAD = '{"disagregasi": "provinsi", "tahun": [2023, 2024]}'


def fake_chat(monkeypatch, answers):
    """Replace llm.chat with a fake that returns `answers` one by one."""
    prompts = []

    def chat(system, user, schema=None):
        assert schema == SCHEMA  # chat_json hands the schema to the API
        prompts.append(user)
        return answers.pop(0)

    monkeypatch.setattr(llm, "chat", chat)
    return prompts


def test_chat_json_valid_first_time(monkeypatch):
    prompts = fake_chat(monkeypatch, [GOOD])
    assert llm.chat_json("sys", "file text", SCHEMA) == {
        "disagregasi": "Provinsi",
        "tahun": [2023, 2024],
    }
    assert len(prompts) == 1


def test_chat_json_retries_with_the_problems(monkeypatch):
    prompts = fake_chat(monkeypatch, [BAD, GOOD])
    assert llm.chat_json("sys", "file text", SCHEMA)["disagregasi"] == "Provinsi"
    assert len(prompts) == 2
    assert "'provinsi' is not one of" in prompts[1]


def test_chat_json_retries_after_no_json(monkeypatch):
    prompts = fake_chat(monkeypatch, ["Maaf, saya tidak bisa.", GOOD])
    assert llm.chat_json("sys", "file text", SCHEMA)["tahun"] == [2023, 2024]
    assert "the answer contains no JSON object" in prompts[1]


def test_chat_json_gives_up_after_two_wrong_answers(monkeypatch):
    fake_chat(monkeypatch, [BAD, "Maaf, saya tidak bisa."])
    with pytest.raises(ValueError):
        llm.chat_json("sys", "file text", SCHEMA)


# --- llm.chat with a fake Anthropic client: what is sent, and how the reply is read


def block(type, text):
    return SimpleNamespace(type=type, text=text)


def fake_client(monkeypatch, reply=None, error=None):
    """Replace the Anthropic client; returns the list of requests that were made."""
    requests_made = []

    def create(**request):
        requests_made.append(request)
        if error is not None:
            raise error
        return reply

    fake = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm, "client", lambda: fake)
    return requests_made


def reply(*blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason)


def test_chat_sends_one_user_message_and_reads_the_text_blocks(monkeypatch):
    sent = fake_client(
        monkeypatch, reply(block("thinking", ""), block("text", " Makna berkas. "))
    )
    assert llm.chat("system prompt", "file text") == "Makna berkas."
    request = sent[0]
    assert request["model"] == llm.CHAT_MODEL == "claude-sonnet-5-5"
    assert request["system"] == "system prompt"
    assert request["messages"] == [{"role": "user", "content": "file text"}]
    assert request["max_tokens"] == llm.MAX_TOKENS
    assert request["output_config"] == {"effort": llm.EFFORT}
    assert request["fallbacks"] == "default"
    assert request["betas"] == [llm.FALLBACK_BETA]
    # this model rejects a temperature, so none is sent
    assert "temperature" not in request


def test_chat_with_a_schema_asks_for_structured_output(monkeypatch):
    sent = fake_client(monkeypatch, reply(block("text", GOOD)))
    assert llm.chat("sys", "file text", SCHEMA) == GOOD
    assert sent[0]["output_config"] == {
        "effort": llm.EFFORT,
        "format": {"type": "json_schema", "schema": SCHEMA},
    }


@pytest.mark.parametrize(
    "stop_reason, message", [("refusal", "declined"), ("max_tokens", "cut off")]
)
def test_chat_fails_loudly_on_an_unfinished_answer(monkeypatch, stop_reason, message):
    fake_client(monkeypatch, reply(block("text", "{"), stop_reason=stop_reason))
    with pytest.raises(RuntimeError, match=message):
        llm.chat("sys", "file text")


def test_chat_json_end_to_end_with_the_fake_client(monkeypatch):
    sent = fake_client(monkeypatch, reply(block("text", GOOD)))
    assert llm.chat_json("sys", "file text", SCHEMA)["tahun"] == [2023, 2024]
    # the schema travels in output_config, not in the prompt text
    assert sent[0]["messages"][0]["content"] == "file text"


def test_check_claude_without_credentials(monkeypatch):
    def retrieve(model):
        raise TypeError("Could not resolve authentication method.")

    fake = SimpleNamespace(models=SimpleNamespace(retrieve=retrieve))
    monkeypatch.setattr(llm, "client", lambda: fake)
    with pytest.raises(RuntimeError, match="ant auth login"):
        llm.check_claude()


def test_check_models_needs_both(monkeypatch):
    called = []
    monkeypatch.setattr(llm, "check_claude", lambda: called.append("claude"))
    monkeypatch.setattr(llm, "check_ollama", lambda: called.append("ollama"))
    llm.check_models()
    assert called == ["claude", "ollama"]


def objects(schema):
    """Every object schema inside a JSON schema."""
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            yield schema
        for value in schema.values():
            yield from objects(value)
    elif isinstance(schema, list):
        for value in schema:
            yield from objects(value)


def test_the_schemas_fit_structured_outputs():
    """The API rejects a schema with an object that allows other keys."""
    import prompts

    for schema in (prompts.SCHEMA_FORMAT, prompts.JUDGE_SCHEMA):
        found = list(objects(schema))
        assert found
        assert all(o.get("additionalProperties") is False for o in found)
