import re

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

import llm

DB_URL = "postgresql://postgres:demo@localhost:5433/postgres"
DB_SCHEMA = "schemait"

DDL = f"""
CREATE TABLE IF NOT EXISTS dataset (
    id            serial PRIMARY KEY,
    nama_dataset  text NOT NULL,
    nama_key      text NOT NULL UNIQUE          -- norm_key(nama_dataset)
);

CREATE TABLE IF NOT EXISTS entry (
    id            serial PRIMARY KEY,
    dataset_id    int REFERENCES dataset(id),   -- NULL while the entry is a draft
    file_name     text NOT NULL,
    sheet         text,                         -- the sheet this entry was read from; NULL for csv
    status        text NOT NULL CHECK (status IN ('draft', 'accepted', 'merged')),
    merged_into   int REFERENCES entry(id),
    meaning_text  text NOT NULL,                -- extraction call 1
    schema        jsonb NOT NULL,               -- extraction call 2
    disagregasi   text,
    sumber_key    text,                         -- norm_key of the source acronym
    years         jsonb NOT NULL DEFAULT '[]',
    created_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS entry_column (
    entry_id       int NOT NULL REFERENCES entry(id) ON DELETE CASCADE,
    position       int NOT NULL,
    nama_kolom     text NOT NULL,
    nama_elemen    text,
    peran          text,
    tipe_data      text,
    format_panjang int,
    keterangan     text,
    PRIMARY KEY (entry_id, position)
);

CREATE TABLE IF NOT EXISTS embedding (
    entry_id   int PRIMARY KEY REFERENCES entry(id) ON DELETE CASCADE,
    model      text NOT NULL,
    doc_text   text NOT NULL,
    vector     vector({llm.EMBED_DIM}) NOT NULL
);

CREATE TABLE IF NOT EXISTS proposal (
    id            serial PRIMARY KEY,
    entry_id      int NOT NULL REFERENCES entry(id) ON DELETE CASCADE,   -- the draft
    match_id      int REFERENCES entry(id),                              -- nearest accepted entry
    verdict       text NOT NULL CHECK (verdict IN
                      ('duplicate', 'enrichment', 'new_source', 'new_dataset', 'needs_review')),
    kinds         jsonb NOT NULL DEFAULT '[]',
    similarity    numeric,
    judge         jsonb,                                                 -- {{verdict, reason}}
    details       jsonb NOT NULL DEFAULT '{{}}',
    proposal_text text NOT NULL,
    status        text NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'accepted', 'superseded')),
    created_at    timestamptz NOT NULL DEFAULT now()
);

-- one uploaded file, sent through api.py; the job is its processing by worker.py
CREATE TABLE IF NOT EXISTS submission (
    id                text PRIMARY KEY,                                  -- 'sub_' + 12 hex digits
    job_id            text NOT NULL UNIQUE,                              -- 'job_' + 12 hex digits
    file_name         text NOT NULL,
    sheet             text,
    size_bytes        int NOT NULL,
    sha256            text NOT NULL,
    file_bytes        bytea NOT NULL,                                    -- the upload, unchanged
    uploaded_at       timestamptz NOT NULL DEFAULT now(),
    status            text NOT NULL DEFAULT 'processing' CHECK (status IN
                          ('processing', 'draft', 'accepted', 'merged', 'rejected')),
    job_status        text NOT NULL DEFAULT 'processing' CHECK (job_status IN
                          ('processing', 'completed', 'failed')),
    progress          int NOT NULL DEFAULT 0 CHECK (progress BETWEEN 0 AND 100),
    message           text NOT NULL DEFAULT 'Menunggu antrean.',
    entry_id          int REFERENCES entry(id) ON DELETE SET NULL,       -- NULL again after a reject
    verdict           text,
    similarity        numeric,
    matched_file_name text,
    reason_short      text,
    proposal          jsonb,     -- the proposal as the API shows it; kept after a reject
    decision          jsonb
);

CREATE TABLE IF NOT EXISTS entry_history (
    id               serial PRIMARY KEY,
    entry_id         int NOT NULL REFERENCES entry(id),
    proposal_id      int REFERENCES proposal(id),                        -- the proposal that was accepted
    submission_id    text REFERENCES submission(id),                     -- the upload, if it came from the API
    proposed_verdict text,                                               -- differs from action if a reviewer overrode it
    action           text NOT NULL,
    before           jsonb,
    after            jsonb,
    decided_by       text NOT NULL,
    decided_at       timestamptz NOT NULL DEFAULT now()
);

-- catalogues created before the submission table existed
ALTER TABLE entry_history ADD COLUMN IF NOT EXISTS submission_id text REFERENCES submission(id);
ALTER TABLE entry_history ADD COLUMN IF NOT EXISTS proposed_verdict text;
-- catalogues created when one file was one entry; their entries keep sheet = NULL
ALTER TABLE entry ADD COLUMN IF NOT EXISTS sheet text;
"""

DROP = """
DROP TABLE IF EXISTS entry_history, submission, proposal, embedding, entry_column, entry, dataset
    CASCADE;
"""


def connect(schema=DB_SCHEMA):
    """Open a connection that works inside `schema` and understands the vector type."""
    conn = psycopg.connect(DB_URL, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.execute(t"CREATE SCHEMA IF NOT EXISTS {schema:i}")
    conn.execute(t"SET search_path TO {schema:i}, public")
    register_vector(conn)
    return conn


def init_db(conn, reset=False):
    """Create the tables if they don't exist yet; reset=True deletes them (and all data) first."""
    if reset:
        conn.execute(DROP)
    conn.execute(DDL)


def norm_key(s):
    """Lowercase, keep letters and digits, collapse spaces. Used for comparing names."""
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-z]+", " ", str(s or "").lower())).strip()


def source_key(card):
    """The source as a comparable key: the acronym if there is one, else the full name."""
    return norm_key(card["sumber_singkatan"] or card["sumber_data"]) or None


def embed_text(card):
    """The text that is embedded: name and definition, never source, level or years."""
    return f"{card['nama_dataset']}. {card['definisi']}"


def upsert_dataset(conn, nama):
    """Id of the dataset with this name's key; the row is created if it doesn't exist."""
    row = conn.execute(
        """INSERT INTO dataset (nama_dataset, nama_key) VALUES (%s, %s)
        ON CONFLICT (nama_key) DO UPDATE SET nama_key = EXCLUDED.nama_key
        RETURNING id""",
        (nama, norm_key(nama)),
    ).fetchone()
    assert row is not None
    return row[0]


def label(card):
    """How an entry is named to a person: the file, and the sheet if it came from a workbook."""
    name = f"'{card['file_name']}'"
    if card.get("sheet") is not None:
        name += f" (sheet '{card['sheet']}')"
    return name


# ext stands for extract
def store_card(conn, ext, status):
    """
    Write one extraction (one sheet of one file) as an entry with its columns and embedding.
    Returns the entry id.
    """
    card = ext["schema"]
    doc = embed_text(card)
    vector = llm.embed([doc])[0]
    with conn.transaction():
        dataset_id = (
            upsert_dataset(conn, card["nama_dataset"]) if status == "accepted" else None
        )
        row = conn.execute(
            """INSERT INTO entry (dataset_id, file_name, sheet, status, meaning_text, schema,
                                    disagregasi, sumber_key, years)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            (
                dataset_id,
                ext["file_name"],
                ext.get("sheet"),  # None for a csv
                status,
                ext["meaning"],
                Jsonb(card),
                card["disagregasi"],
                source_key(card),
                Jsonb(sorted(set(card["tahun"]))),
            ),
        ).fetchone()
        assert row is not None
        entry_id = row[0]
        for pos, k in enumerate(card["kolom"], 1):
            conn.execute(
                """INSERT INTO entry_column (entry_id, position, nama_kolom, nama_elemen,
                                            peran, tipe_data, format_panjang, keterangan)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    entry_id,
                    pos,
                    k["nama_kolom"],
                    k["nama_elemen"],
                    k["peran"],
                    k["tipe_data"],
                    k["format_panjang"],
                    k["keterangan"],
                ),
            )
        conn.execute(
            "INSERT INTO embedding (entry_id, model, doc_text, vector) VALUES (%s, %s, %s, %s)",
            (entry_id, llm.EMBED_MODEL, doc, vector),
        )
    return entry_id


def count_accepted(conn):
    """How many entires the catalogue holds; 0 means scenario 1."""
    row = conn.execute(
        "SELECT count(*) FROM entry WHERE status = 'accepted'"
    ).fetchone()
    assert row is not None
    return row[0]


def card(conn, entry_id):
    """Everything the matcher needs about one entry, read back from the database."""
    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(
            """SELECT e.*, d.nama_dataset AS dataset_name
            FROM entry e LEFT JOIN dataset d ON d.id = e.dataset_id
            WHERE e.id = %s""",
            (entry_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"entry {entry_id} does not exist")
        row["columns"] = [
            r["nama_kolom"]
            for r in cur.execute(
                "SELECT nama_kolom from entry_column WHERE entry_id = %s ORDER BY position",
                (entry_id,),
            )
        ]
    return row


def nearest(conn, entry_id):
    """The accepted entry closest to this entry's vector, or None if there is none."""
    row = conn.execute(
        """SELECT e.id, round((1 - (v.vector <=> nv.vector))::numeric, 4)
        FROM entry e
        JOIN embedding v ON v.entry_id = e.id
        JOIN embedding nv ON nv.entry_id = %s
        WHERE e.status = 'accepted' AND e.id <> %s
        ORDER BY v.vector <=> nv.vector
        LIMIT 1""",
        (entry_id, entry_id),
    ).fetchone()
    return None if row is None else {"id": row[0], "similarity": float(row[1])}


def save_proposal(conn, entry_id, res):
    """Store a matcher result as the open proposal of this draft; an older open one is superseded."""
    with conn.transaction():
        conn.execute(
            "UPDATE proposal SET status = 'superseded' WHERE entry_id = %s AND status = 'open'",
            (entry_id,),
        )
        row = conn.execute(
            """INSERT INTO proposal (entry_id, match_id, verdict, kinds, similarity, judge,
                                     details, proposal_text)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            (
                entry_id,
                res["match_id"],
                res["verdict"],
                Jsonb(res["kinds"]),
                res["similarity"],
                None if res["judge"] is None else Jsonb(res["judge"]),
                Jsonb(res["details"]),
                res["proposal_text"],
            ),
        ).fetchone()
    assert row is not None
    return row[0]


def open_proposal(conn, entry_id):
    """The open proposal of this draft as a dict, or None if there is none."""
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            "SELECT * FROM proposal WHERE entry_id = %s AND status = 'open'",
            (entry_id,),
        ).fetchone()


def list_entries(conn):
    """One row per entry with its latest proposal's verdict, for `cli.py list`."""
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            """SELECT e.id, e.file_name, e.sheet, e.status, e.merged_into, e.years,
                      (SELECT p.verdict FROM proposal p WHERE p.entry_id = e.id
                       ORDER BY p.id DESC LIMIT 1) AS verdict
            FROM entry e ORDER BY e.id"""
        ).fetchall()
