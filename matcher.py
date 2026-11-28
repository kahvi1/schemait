from typing import Any

import catalogue
import llm
import prompts

# below this the nearest entry is not even a candidate; never tested with an unrelated file
SIM_THRESHOLD = 0.60


def describe(c):
    """What the judge sees of one entry: its names and definition."""
    s = c["schema"]
    return (
        f"Nama dataset: {s['nama_dataset']}\n"
        f"Nama entitas: {s['nama_entitas']}\n"
        f"Definisi: {s['definisi']}"
    )


def judge(a, b):
    """Ask Gemma whether entries a and b describe the same indicator."""
    prompt = f"DESKRIPSI A:\n{describe(a)}\n\nDESKRIPSI B:\n{describe(b)}"
    return llm.chat_json(prompts.JUDGE_SYSTEM, prompt, prompts.JUDGE_SCHEMA)


def decide(new, tgt, similarity, judge_fn, threshold=SIM_THRESHOLD) -> dict[str, Any]:
    """
    Steps 1-5 of the matcher, without database or Gemma.

    Args:
        new: the draft, from catalogue.card
        tgt: the nearest accepted entry, from catalogue.card; None if there is none
        similarity: of new and tgt; None if tgt is None
        judge_fn: called as judge_fn(new, tgt) only when similarity >= threshold
        threshold: SIM_THRESHOLD unless a test passes another one

    Return:
        dict with verdict, proposal_text (Indonesian), match_id, similarity,
        judge, kinds, details and log (one line per step)
    """
    res: dict[str, Any] = {
        "match_id": None,
        "similarity": None,
        "judge": None,
        "kinds": [],
        "details": {},
        "log": [],
    }
    log = res["log"].append
    name = f"'{new['file_name']}'"

    def finish(verdict, text):
        if res["judge"]:
            text += f" Alasan penilai LLM: {res['judge']['reason']}"
        log(f"-> {verdict}")
        return {**res, "verdict": verdict, "proposal_text": text}

    # 1. nearest vector
    if tgt is None:
        log("1. catalogue is empty")
        return finish(
            "new_dataset",
            f"Katalog masih kosong. Usulan: simpan {name} sebagai dataset baru "
            f"'{new['schema']['nama_dataset']}'.",
        )
    res["match_id"], res["similarity"] = tgt["id"], similarity
    log(
        f"1. nearest: #{tgt['id']} '{tgt['file_name']}', similarity {similarity:.4f} "
        f"(threshold {threshold})"
    )
    if similarity < threshold:
        return finish(
            "new_dataset",
            f"Berkas {name} tidak mirip dengan entri mana pun di katalog "
            f"(kemiripan tertinggi {similarity:.2f} dengan entri #{tgt['id']}). "
            f"Usulan: tambahkan sebagai dataset baru '{new['schema']['nama_dataset']}'.",
        )

    # 2. same indicator?
    res["judge"] = judge_fn(new, tgt)
    log(f"2. judge: {res['judge']['verdict']}")
    if res["judge"]["verdict"] == "different":
        return finish(
            "new_dataset",
            f"Berkas {name} mengukur indikator lain dari entri terdekat #{tgt['id']} "
            f"('{tgt['schema']['nama_dataset']}'). Usulan: tambahkan sebagai dataset baru "
            f"'{new['schema']['nama_dataset']}'.",
        )
    if res["judge"]["verdict"] == "unsure":
        return finish(
            "needs_review",
            f"Berkas {name} perlu ditinjau: penilai LLM tidak yakin apakah indikatornya "
            f"sama dengan entri #{tgt['id']}.",
        )

    # 3. level
    log(f"3. level: {new['disagregasi']} vs {tgt['disagregasi']}")
    if new["disagregasi"] != tgt["disagregasi"]:
        return finish(
            "needs_review",
            f"Berkas {name} perlu ditinjau: indikatornya sama dengan entri #{tgt['id']}, "
            f"tetapi tingkat wilayahnya berbeda ({new['disagregasi']} vs "
            f"{tgt['disagregasi']}).",
        )

    # 4. source
    log(f"4. source: {new['sumber_key']!r} vs {tgt['sumber_key']!r}")
    if not new["sumber_key"] or not tgt["sumber_key"]:
        return finish(
            "needs_review",
            f"Berkas {name} perlu ditinjau: sumber data tidak diketahui, sehingga "
            f"tidak dapat dibedakan antara duplikat, pengayaan, atau sumber baru.",
        )
    if new["sumber_key"] != tgt["sumber_key"]:
        return finish(
            "new_source",
            f"Berkas {name} mengukur indikator yang sama dengan entri #{tgt['id']} "
            f"('{tgt['schema']['nama_dataset']}', {tgt['schema']['sumber_singkatan']}), "
            f"tetapi dari sumber lain ({new['schema']['sumber_singkatan']}). Usulan: tambahkan "
            f"sebagai entri baru di bawah dataset '{tgt['dataset_name']}'.",
        )

    # 5. years and columns
    new_years = sorted(set(new["years"]) - set(tgt["years"]))
    new_cols = [c for c in new["columns"] if c not in tgt["columns"]]
    missing_cols = [c for c in tgt["columns"] if c not in new["columns"]]
    res["details"] = {
        "new_years": new_years,
        "known_years": sorted(set(new["years"]) & set(tgt["years"])),
        "new_columns": new_cols,
        "missing_columns": missing_cols,
    }
    log(
        f"5. years {new['years']} vs {tgt['years']}: new {new_years}; "
        f"new columns {new_cols}, missing {missing_cols}"
    )
    res["kinds"] = (["new_year"] if new_years else []) + (
        ["new_column"] if new_cols else []
    )
    note = (
        f" Kolom entri #{tgt['id']} yang tidak ada di berkas baru: {', '.join(missing_cols)}."
        if missing_cols
        else ""
    )
    if res["kinds"]:
        parts = (
            [f"tahun baru {', '.join(map(str, new_years))}"] if new_years else []
        ) + ([f"kolom baru {', '.join(new_cols)}"] if new_cols else [])
        return finish(
            "enrichment",
            f"Berkas {name} memperkaya entri #{tgt['id']} (sumber dan tingkat wilayah sama) "
            f"dengan {' dan '.join(parts)}. Usulan: gabungkan ke entri #{tgt['id']}.{note}",
        )
    return finish(
        "duplicate",
        f"Berkas {name} adalah duplikat dari entri #{tgt['id']}: indikator, tingkat wilayah, "
        f"sumber, kolom, dan tahun ({', '.join(map(str, new['years']))}) sudah ada di katalog. "
        f"Usulan: tidak ada perubahan.{note}",
    )


def match(conn, entry_id):
    """Match a draft against the catalogue and store the result as its open proposal."""
    new = catalogue.card(conn, entry_id)
    if new["status"] != "draft":
        raise ValueError(
            f"entry {entry_id} is {new['status']}, only a draft can be matched"
        )
    near = catalogue.nearest(conn, entry_id)
    if near is None:
        res = decide(new, None, None, judge)
    else:
        res = decide(new, catalogue.card(conn, near["id"]), near["similarity"], judge)
    res["proposal_id"] = catalogue.save_proposal(conn, entry_id, res)
    return res
