"""Shared pytest fixtures for NeuroRoute."""

from __future__ import annotations

import pytest

from backend.config import Config
from backend.database.db import DatabaseManager
from backend.database.repositories import RequestRepository


@pytest.fixture()
def temp_config(tmp_path):
    db_file = tmp_path / "test_neuroroute.db"
    return Config(
        database_url=f"sqlite:///{db_file}",
        gemini_api_key="",
        gemini_fast_model="gemini-3.5-flash-lite",
        gemini_advanced_model="gemini-4-hydrogen",
    )


@pytest.fixture()
def temp_db(temp_config):
    db = DatabaseManager(temp_config.sqlite_path)
    db.initialize()
    return db


@pytest.fixture()
def temp_repo(temp_db):
    return RequestRepository(temp_db)
