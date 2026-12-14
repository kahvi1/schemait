import os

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

    def chat(system, user):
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


def test_check_prompt_refuses_what_may_not_fit():
    room = llm.NUM_CTX - llm.NUM_PREDICT - llm.TEMPLATE_MARGIN
    llm.check_prompt("s" * 100, "u" * (room - 100))
    with pytest.raises(ValueError, match="too large for the model"):
        llm.check_prompt("s" * 100, "u" * (room - 99))


def test_chat_does_not_send_a_prompt_that_is_too_large(monkeypatch):
    def post(*args, **kwargs):
        raise AssertionError("the request must not be sent")

    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(ValueError, match="too large for the model"):
        llm.chat("system", "2024,11,31.2\n" * 2000)
