import pytest

import accept
import catalogue
import matcher
from test_catalogue import count, store, vec

SEED_YEARS = [2021, 2022, 2024]


def judge_says(monkeypatch, verdict):
    monkeypatch.setattr(
        matcher, "judge", lambda a, b: {"verdict": verdict, "reason": "Alasan uji."}
    )


def seed(conn, monkeypatch):
    """The catalogue of the POC: stunting, Provinsi, SSGI, 2021/2022/2024."""
    return store(
        conn,
        monkeypatch,
        "Prevalensi Stunting Balita",
        vec(1, 0),
        "accepted",
        file_name="seed.xlsx",
        sumber_singkatan="SSGI",
        tahun=SEED_YEARS,
    )


def draft(conn, monkeypatch, name="Prevalensi Stunting Balita", vector=None, **changes):
    """A matched draft; `changes` replace card fields."""
    changes = {"sumber_singkatan": "SSGI", "tahun": SEED_YEARS} | changes
    d = store(
        conn,
        monkeypatch,
        name,
        vec(0.99, 0.141) if vector is None else vector,
        "draft",
        file_name="new.xlsx",
        **changes,
    )
    matcher.match(conn, d)
    return d


def status(conn, entry_id):
    c = catalogue.card(conn, entry_id)
    return c["status"], c["merged_into"], c["dataset_id"]


def test_accept_enrichment_merges_years_and_columns(conn, monkeypatch):
    judge_says(monkeypatch, "same")
    s = seed(conn, monkeypatch)
    extra = {
        "nama_kolom": "catatan",
        "nama_elemen": "Catatan",
        "peran": "lainnya",
        "tipe_data": "text",
        "format_panjang": None,
        "keterangan": "Catatan.",
    }
    kolom = catalogue.card(conn, s)["schema"]["kolom"] + [extra]
    d = draft(conn, monkeypatch, tahun=[2025], kolom=kolom)
    assert catalogue.open_proposal(conn, d)["verdict"] == "enrichment"

    assert accept.accept(conn, d, decided_by="kahvi")[0] == "enrichment"

    t = catalogue.card(conn, s)
    assert t["years"] == [2021, 2022, 2024, 2025]
    assert t["schema"]["tahun"] == [2021, 2022, 2024, 2025]
    assert t["columns"] == ["periode", "kode_wil_dagri", "nilai", "catatan"]
    assert status(conn, d) == ("merged", s, None)
    h = conn.execute(
        "SELECT entry_id, action, before, after, decided_by FROM entry_history"
    ).fetchall()
    assert len(h) == 1
    assert h[0][:2] == (s, "enrichment")
    assert h[0][2]["years"] == SEED_YEARS
    assert h[0][3]["years"] == [2021, 2022, 2024, 2025]
    assert h[0][4] == "kahvi"


def test_accept_enrichment_does_not_reembed_an_unchanged_text(conn, monkeypatch):
    judge_says(monkeypatch, "same")
    s = seed(conn, monkeypatch)
    d = draft(conn, monkeypatch, tahun=[2025])

    def no_embed(texts):
        raise AssertionError(
            "embed must not be called: name and definition did not change"
        )

    monkeypatch.setattr(accept.llm, "embed", no_embed)
    accept.accept(conn, d)
    assert catalogue.card(conn, s)["years"] == [2021, 2022, 2024, 2025]


def test_after_enrichment_the_same_file_is_a_duplicate(conn, monkeypatch):
    judge_says(monkeypatch, "same")
    seed(conn, monkeypatch)
    accept.accept(conn, draft(conn, monkeypatch, tahun=[2025]))
    again = draft(conn, monkeypatch, tahun=[2025])
    assert catalogue.open_proposal(conn, again)["verdict"] == "duplicate"


def test_accept_duplicate_leaves_the_target_unchanged(conn, monkeypatch):
    judge_says(monkeypatch, "same")
    s = seed(conn, monkeypatch)
    before = catalogue.card(conn, s)
    d = draft(conn, monkeypatch)
    assert accept.accept(conn, d)[0] == "duplicate"
    after = catalogue.card(conn, s)
    assert (after["years"], after["columns"], after["schema"]) == (
        before["years"],
        before["columns"],
        before["schema"],
    )
    assert status(conn, d) == ("merged", s, None)
    assert count(conn, "entry_history") == 1


def test_accept_new_source_joins_the_targets_dataset(conn, monkeypatch):
    judge_says(monkeypatch, "same")
    s = seed(conn, monkeypatch)
    d = draft(conn, monkeypatch, sumber_singkatan="SKI", tahun=[2023])
    assert accept.accept(conn, d)[0] == "new_source"
    assert status(conn, d) == ("accepted", None, catalogue.card(conn, s)["dataset_id"])


def test_accept_new_dataset_gets_its_own_dataset(conn, monkeypatch):
    judge_says(monkeypatch, "different")
    s = seed(conn, monkeypatch)
    d = draft(conn, monkeypatch, name="Prevalensi Underweight Balita")
    assert accept.accept(conn, d)[0] == "new_dataset"
    st, merged_into, dataset_id = status(conn, d)
    assert (st, merged_into) == ("accepted", None)
    assert dataset_id not in (None, catalogue.card(conn, s)["dataset_id"])
    assert count(conn, "dataset") == 2


def test_accept_refuses_needs_review(conn, monkeypatch):
    judge_says(monkeypatch, "unsure")
    seed(conn, monkeypatch)
    d = draft(conn, monkeypatch)
    with pytest.raises(ValueError, match="needs_review"):
        accept.accept(conn, d)
    assert status(conn, d) == ("draft", None, None)


def test_accept_refuses_without_a_proposal(conn, monkeypatch):
    seed(conn, monkeypatch)
    d = store(conn, monkeypatch, "Prevalensi Stunting Balita", vec(1, 0), "draft")
    with pytest.raises(ValueError, match="run match first"):
        accept.accept(conn, d)


def test_accept_twice_is_refused(conn, monkeypatch):
    judge_says(monkeypatch, "same")
    seed(conn, monkeypatch)
    d = draft(conn, monkeypatch)
    accept.accept(conn, d)
    with pytest.raises(ValueError, match="only a draft"):
        accept.accept(conn, d)


def test_accept_refuses_a_stale_proposal(conn, monkeypatch):
    # two 2025 files are proposed as enrichments of the seed; the first one is accepted,
    # so the second proposal describes a seed that no longer exists
    judge_says(monkeypatch, "same")
    seed(conn, monkeypatch)
    first = draft(conn, monkeypatch, tahun=[2025])
    second = draft(conn, monkeypatch, tahun=[2025])
    accept.accept(conn, first)
    with pytest.raises(ValueError, match="run match again"):
        accept.accept(conn, second)
    matcher.match(conn, second)
    assert catalogue.open_proposal(conn, second)["verdict"] == "duplicate"


def test_accept_writes_nothing_if_embedding_fails(conn, monkeypatch):
    judge_says(monkeypatch, "same")
    s = seed(conn, monkeypatch)
    d = draft(conn, monkeypatch, tahun=[2025])
    # a changed definition forces a new embedding; make that fail
    conn.execute("UPDATE embedding SET doc_text = 'old text' WHERE entry_id = %s", (s,))

    def broken_embed(texts):
        raise RuntimeError("Ollama is down")

    monkeypatch.setattr(accept.llm, "embed", broken_embed)
    with pytest.raises(RuntimeError):
        accept.accept(conn, d)
    assert catalogue.card(conn, s)["years"] == SEED_YEARS
    assert status(conn, d) == ("draft", None, None)
    assert count(conn, "entry_history") == 0


# --- a reviewer's own verdict, reject, and the history of an auto-accepted entry


def history(conn, entry_id):
    return conn.execute(
        """SELECT action, proposed_verdict, before IS NULL, after IS NULL, decided_by
        FROM entry_history WHERE entry_id = %s ORDER BY id""",
        (entry_id,),
    ).fetchall()


def test_reviewer_verdict_on_needs_review(conn, monkeypatch):
    judge_says(monkeypatch, "unsure")
    s = seed(conn, monkeypatch)
    d = draft(conn, monkeypatch, tahun=[2025])
    assert accept.accept(conn, d, "kahvi", verdict="enrichment") == ("enrichment", s)
    assert catalogue.card(conn, s)["years"] == [2021, 2022, 2024, 2025]
    assert history(conn, s) == [("enrichment", "needs_review", False, False, "kahvi")]


def test_reviewer_verdict_overrides_a_proposal(conn, monkeypatch):
    judge_says(monkeypatch, "same")
    s = seed(conn, monkeypatch)
    d = draft(conn, monkeypatch)  # proposed: duplicate
    assert accept.accept(conn, d, verdict="new_source")[0] == "new_source"
    assert status(conn, d) == ("accepted", None, catalogue.card(conn, s)["dataset_id"])
    assert history(conn, d) == [("new_source", "duplicate", True, False, "reviewer")]


@pytest.mark.parametrize(
    "verdict, target, code",
    [
        ("needs_review", None, "bad_verdict"),
        ("merged", None, "bad_verdict"),
        ("enrichment", 999, "target_not_found"),
    ],
)
def test_reviewer_verdict_errors(conn, monkeypatch, verdict, target, code):
    judge_says(monkeypatch, "unsure")
    seed(conn, monkeypatch)
    d = draft(conn, monkeypatch)
    with pytest.raises(accept.AcceptError) as e:
        accept.accept(conn, d, verdict=verdict, target_id=target)
    assert e.value.code == code


def test_reviewer_target_must_be_accepted(conn, monkeypatch):
    judge_says(monkeypatch, "unsure")
    seed(conn, monkeypatch)
    other = draft(conn, monkeypatch)
    d = draft(conn, monkeypatch)
    with pytest.raises(accept.AcceptError) as e:
        accept.accept(conn, d, verdict="duplicate", target_id=other)
    assert e.value.code == "bad_target"
    with pytest.raises(accept.AcceptError) as e:
        accept.accept(conn, d, verdict="duplicate", target_id=d)
    assert e.value.code == "bad_target"


def test_reject_deletes_the_draft(conn, monkeypatch):
    judge_says(monkeypatch, "same")
    s = seed(conn, monkeypatch)
    d = draft(conn, monkeypatch, tahun=[2025])
    assert accept.reject(conn, d, "kahvi") == "enrichment"
    assert conn.execute("SELECT 1 FROM entry WHERE id = %s", (d,)).fetchone() is None
    assert count(conn, "proposal") == 0
    assert count(conn, "embedding") == 1
    assert catalogue.card(conn, s)["years"] == SEED_YEARS
    assert history(conn, s) == [("rejected", "enrichment", False, False, "kahvi")]


def test_reject_without_a_proposal(conn, monkeypatch):
    seed(conn, monkeypatch)
    d = store(conn, monkeypatch, "Prevalensi Stunting Balita", vec(1, 0), "draft")
    assert accept.reject(conn, d) is None
    assert count(conn, "entry_history") == 0


def test_reject_only_drafts(conn, monkeypatch):
    s = seed(conn, monkeypatch)
    with pytest.raises(accept.AcceptError) as e:
        accept.reject(conn, s)
    assert e.value.code == "not_draft"


def test_record_auto_accept(conn, monkeypatch):
    s = seed(conn, monkeypatch)
    accept.record_auto_accept(conn, s)
    assert history(conn, s) == [("auto_accepted", None, True, False, "system")]
    snap = conn.execute("SELECT after FROM entry_history").fetchone()[0]
    assert snap["source"] == "SSGI"
    assert snap["columns"][0] == {
        "nama_kolom": "periode",
        "nama_elemen": "Tahun",
        "tipe_data": "integer",
    }


def test_a_rejected_or_duplicate_decision_does_not_make_proposals_stale(
    conn, monkeypatch
):
    judge_says(monkeypatch, "same")
    s = seed(conn, monkeypatch)
    first, second, third = (draft(conn, monkeypatch) for _ in range(3))
    accept.reject(conn, first)
    accept.accept(conn, second)  # duplicate: the seed is unchanged
    assert accept.accept(conn, third) == ("duplicate", s)


def test_new_source_is_not_stale_after_an_enrichment(conn, monkeypatch):
    judge_says(monkeypatch, "same")
    s = seed(conn, monkeypatch)
    enrich = draft(conn, monkeypatch, tahun=[2025])
    ski = draft(conn, monkeypatch, sumber_singkatan="SKI", tahun=[2023])
    accept.accept(conn, enrich)
    assert accept.accept(conn, ski) == ("new_source", s)
