"""Fixtures shared by all test files; pytest loads this file by itself."""

import psycopg
import pytest

import catalogue

TEST_SCHEMA = "schemait_test"


@pytest.fixture
def conn(monkeypatch):
    """A connection to a fresh, empty test schema; dropped again after the test."""
    try:
        c = catalogue.connect(TEST_SCHEMA)
    except psycopg.OperationalError:
        pytest.skip("Postgres is not running on port 5433 (docker start schema-pg)")
    c.execute(t"DROP SCHEMA {TEST_SCHEMA:i} CASCADE")
    c.close()
    c = catalogue.connect(TEST_SCHEMA)
    catalogue.init_db(c)
    # code that connects by itself (cli.py) must also land in the test schema
    monkeypatch.setattr(catalogue, "DB_SCHEMA", TEST_SCHEMA)
    yield c
    c.execute(t"DROP SCHEMA {TEST_SCHEMA:i} CASCADE")
    c.close()
