import os

import pytest

import catalogue
import llm
import matcher
from test_catalogue import store, vec
from test_llm import model_available

# --- the judge

STUNTING = {
    "schema": {
        "nama_dataset": "Prevalensi Stunting Balita",
        "nama_entitas": "Prevalensi Stunting Balita Provinsi SSGI",
        "definisi": "Persentase balita dengan tinggi badan menurut umur di bawah standar.",
    }
}
STUNTING_REWORDED = {
    "schema": {
        "nama_dataset": "Balita Pendek (Stunting)",
        "nama_entitas": "Balita Pendek Provinsi Survei Status Gizi Indonesia",
        "definisi": "Proporsi anak di bawah lima tahun yang tingginya kurang dari standar untuk umurnya.",
    }
}
UNDERWEIGHT = {
    "schema": {
        "nama_dataset": "Prevalensi Underweight Balita",
        "nama_entitas": "Prevalensi Underweight Balita Provinsi SSGI",
        "definisi": "Persentase balita dengan berat badan menurut umur di bawah standar.",
    }
}


def test_describe():
    assert matcher.describe(STUNTING) == (
        "Nama dataset: Prevalensi Stunting Balita\n"
        "Nama entitas: Prevalensi Stunting Balita Provinsi SSGI\n"
        "Definisi: Persentase balita dengan tinggi badan menurut umur di bawah standar."
    )


def test_judge_sends_both_descriptions(monkeypatch):
    prompts_sent = []

    def fake_chat(system, user):
        prompts_sent.append(user)
        return '{"verdict": "different", "reason": "Indikatornya berbeda."}'

    monkeypatch.setattr(llm, "chat", fake_chat)
    result = matcher.judge(STUNTING, UNDERWEIGHT)
    assert result == {"verdict": "different", "reason": "Indikatornya berbeda."}
    assert "DESKRIPSI A:\nNama dataset: Prevalensi Stunting Balita" in prompts_sent[0]
    assert (
        "DESKRIPSI B:\nNama dataset: Prevalensi Underweight Balita" in prompts_sent[0]
    )


def real_judge(a, b):
    if os.environ.get("SCHEMAIT_REAL") != "1":
        pytest.skip("real-model test, run it with: SCHEMAIT_REAL=1 pytest")
    if not model_available(llm.CHAT_MODEL):
        pytest.skip(f"Ollama is not running or {llm.CHAT_MODEL} is not installed")
    result = matcher.judge(a, b)
    print(result)
    return result


def test_judge_real_same_indicator():
    assert real_judge(STUNTING, STUNTING_REWORDED)["verdict"] == "same"


def test_judge_real_different_indicator():
    assert real_judge(STUNTING, UNDERWEIGHT)["verdict"] == "different"


# --- decide: every branch, with cards written by hand and a fake judge


def entry(id, **changes):
    """A card as catalogue.card returns it: the stunting seed, SSGI, Provinsi."""
    e = {
        "id": id,
        "file_name": f"file{id}.xlsx",
        "schema": {
            "nama_dataset": "Prevalensi Stunting Balita",
            "sumber_singkatan": "SSGI",
        },
        "disagregasi": "Provinsi",
        "sumber_key": "ssgi",
        "years": [2021, 2022, 2024],
        "columns": ["periode", "kode_wil_dagri", "nilai"],
        "dataset_name": "Prevalensi Stunting Balita",
    }
    e.update(changes)
    return e


def judge_says(verdict):
    """A fake judge that records its calls."""
    calls = []

    def fake(a, b):
        calls.append((a["id"], b["id"]))
        return {"verdict": verdict, "reason": "Alasan uji."}

    return fake, calls


def test_decide_empty_catalogue():
    fake, calls = judge_says("same")
    res = matcher.decide(entry(2), None, None, fake)
    assert res["verdict"] == "new_dataset"
    assert res["proposal_text"] == (
        "Katalog masih kosong. Usulan: simpan 'file2.xlsx' sebagai dataset baru "
        "'Prevalensi Stunting Balita'."
    )
    assert calls == []


def test_decide_below_threshold_does_not_call_the_judge():
    fake, calls = judge_says("same")
    res = matcher.decide(entry(2), entry(1), 0.59, fake)
    assert res["verdict"] == "new_dataset"
    assert "kemiripan tertinggi 0.59 dengan entri #1" in res["proposal_text"]
    assert calls == []
    assert res["judge"] is None


def test_decide_at_the_threshold_calls_the_judge():
    fake, calls = judge_says("same")
    matcher.decide(entry(2), entry(1), 0.60, fake)
    assert calls == [(2, 1)]


def test_decide_judge_different():
    fake, _ = judge_says("different")
    res = matcher.decide(entry(2), entry(1), 0.86, fake)
    assert res["verdict"] == "new_dataset"
    assert res["proposal_text"].endswith(" Alasan penilai LLM: Alasan uji.")


def test_decide_judge_unsure():
    fake, _ = judge_says("unsure")
    assert matcher.decide(entry(2), entry(1), 0.86, fake)["verdict"] == "needs_review"


def test_decide_other_level():
    fake, _ = judge_says("same")
    res = matcher.decide(entry(2, disagregasi="Kabupaten/Kota"), entry(1), 0.86, fake)
    assert res["verdict"] == "needs_review"
    assert "(Kabupaten/Kota vs Provinsi)" in res["proposal_text"]


@pytest.mark.parametrize("new_key, tgt_key", [(None, "ssgi"), ("ssgi", None)])
def test_decide_source_missing(new_key, tgt_key):
    fake, _ = judge_says("same")
    res = matcher.decide(
        entry(2, sumber_key=new_key), entry(1, sumber_key=tgt_key), 0.86, fake
    )
    assert res["verdict"] == "needs_review"
    assert "sumber data tidak diketahui" in res["proposal_text"]


def test_decide_other_source():
    fake, _ = judge_says("same")
    new = entry(
        2,
        sumber_key="ski",
        schema={"nama_dataset": "Stunting", "sumber_singkatan": "SKI"},
    )
    res = matcher.decide(new, entry(1), 0.88, fake)
    assert res["verdict"] == "new_source"
    assert "tetapi dari sumber lain (SKI)" in res["proposal_text"]
    assert "di bawah dataset 'Prevalensi Stunting Balita'" in res["proposal_text"]


def test_decide_new_year():
    fake, _ = judge_says("same")
    res = matcher.decide(entry(2, years=[2025]), entry(1), 0.99, fake)
    assert res["verdict"] == "enrichment"
    assert res["kinds"] == ["new_year"]
    assert res["details"] == {
        "new_years": [2025],
        "known_years": [],
        "new_columns": [],
        "missing_columns": [],
    }
    assert (
        "dengan tahun baru 2025. Usulan: gabungkan ke entri #1." in res["proposal_text"]
    )


def test_decide_new_column():
    fake, _ = judge_says("same")
    new = entry(2, columns=["periode", "kode_wil_dagri", "nilai", "sumber"])
    res = matcher.decide(new, entry(1), 0.9, fake)
    assert res["verdict"] == "enrichment"
    assert res["kinds"] == ["new_column"]
    assert "dengan kolom baru sumber." in res["proposal_text"]


def test_decide_new_year_and_new_column():
    fake, _ = judge_says("same")
    new = entry(
        2, years=[2024, 2025], columns=["periode", "kode_wil_dagri", "nilai", "sumber"]
    )
    res = matcher.decide(new, entry(1), 0.9, fake)
    assert res["kinds"] == ["new_year", "new_column"]
    assert "dengan tahun baru 2025 dan kolom baru sumber." in res["proposal_text"]


def test_decide_duplicate():
    fake, _ = judge_says("same")
    res = matcher.decide(entry(2), entry(1), 0.78, fake)
    assert res["verdict"] == "duplicate"
    assert res["kinds"] == []
    assert res["proposal_text"] == (
        "Berkas 'file2.xlsx' adalah duplikat dari entri #1: indikator, tingkat wilayah, "
        "sumber, kolom, dan tahun (2021, 2022, 2024) sudah ada di katalog. "
        "Usulan: tidak ada perubahan. Alasan penilai LLM: Alasan uji."
    )


def test_decide_notes_missing_columns():
    fake, _ = judge_says("same")
    res = matcher.decide(entry(2, columns=["periode", "nilai"]), entry(1), 0.78, fake)
    assert res["verdict"] == "duplicate"
    assert (
        "Kolom entri #1 yang tidak ada di berkas baru: kode_wil_dagri."
        in res["proposal_text"]
    )


def test_decide_logs_every_step():
    fake, _ = judge_says("same")
    res = matcher.decide(entry(2), entry(1), 0.78, fake)
    assert [line[:2] for line in res["log"]] == ["1.", "2.", "3.", "4.", "5.", "->"]


# --- match: with the database, a fake embed and a fake judge


def same_judge(monkeypatch):
    monkeypatch.setattr(
        matcher, "judge", lambda a, b: {"verdict": "same", "reason": "Sama."}
    )


def test_match_stores_the_proposal(conn, monkeypatch):
    same_judge(monkeypatch)
    seed = store(
        conn,
        monkeypatch,
        "Stunting",
        vec(1, 0),
        "accepted",
        sumber_singkatan="SSGI",
        tahun=[2021, 2022, 2024],
    )
    draft = store(
        conn,
        monkeypatch,
        "Stunting",
        vec(0.99, 0.141),
        "draft",
        sumber_singkatan="SSGI",
        tahun=[2025],
    )
    res = matcher.match(conn, draft)
    assert (res["verdict"], res["kinds"], res["match_id"]) == (
        "enrichment",
        ["new_year"],
        seed,
    )
    p = catalogue.open_proposal(conn, draft)
    assert p is not None
    assert (p["id"], p["verdict"], p["match_id"]) == (
        res["proposal_id"],
        "enrichment",
        seed,
    )
    assert p["judge"] == {"verdict": "same", "reason": "Sama."}


def test_match_with_no_accepted_entry(conn, monkeypatch):
    draft = store(conn, monkeypatch, "Stunting", vec(1, 0), "draft")
    assert matcher.match(conn, draft)["verdict"] == "new_dataset"


def test_match_only_drafts(conn, monkeypatch):
    seed = store(conn, monkeypatch, "Stunting", vec(1, 0), "accepted")
    with pytest.raises(ValueError):
        matcher.match(conn, seed)
