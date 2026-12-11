from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg import Connection

from app.db.settings import DatabaseSettings

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

# Схема уже применена в этом процессе: повторно DDL не выполняем.
_ensured_schemas: set[tuple[str, int, str, str]] = set()


@contextmanager
def connect(
    settings: DatabaseSettings,
    *,
    register_vector_type: bool = True,
) -> Iterator[Connection]:
    """Открывает соединение и коммитит транзакцию при выходе без ошибок."""
    try:
        connection = psycopg.connect(**settings.connection_kwargs)
    except psycopg.OperationalError as error:
        raise RuntimeError(
            f"Не удалось подключиться к PostgreSQL ({settings.redacted}). "
            "Проверьте, что контейнер запущен: docker compose up -d"
        ) from error

    with connection:
        if register_vector_type:
            register_vector(connection)
        yield connection


def ensure_schema(settings: DatabaseSettings) -> None:
    """Создаёт расширение pgvector, таблицы и индексы (идемпотентно)."""
    key = (settings.host, settings.port, settings.database, settings.user)
    if key in _ensured_schemas:
        return

    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    try:
        with connect(settings, register_vector_type=False) as connection:
            connection.execute(schema_sql)
    except psycopg.errors.InsufficientPrivilege as error:
        raise ValueError(
            "Не хватает прав на установку расширения vector. Подключитесь "
            "пользователем с подходящими правами или выполните CREATE "
            "EXTENSION vector вручную."
        ) from error

    _ensured_schemas.add(key)
