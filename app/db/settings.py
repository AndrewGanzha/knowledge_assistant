import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv
from psycopg.conninfo import conninfo_to_dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5432
DEFAULT_DATABASE = "knowledge_assistant"
DEFAULT_USER = "knowledge"
DEFAULT_PASSWORD = "knowledge"

_CONNINFO_KEYS = frozenset({"host", "port", "dbname", "user", "password"})


@dataclass(frozen=True, slots=True)
class DatabaseSettings:
    host: str
    port: int
    database: str
    user: str
    password: str = ""
    # Остальные параметры строки подключения: sslmode, connect_timeout и т.п.
    extra: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        for name, value in (
            ("host", self.host),
            ("database", self.database),
            ("user", self.user),
        ):
            if not value.strip():
                raise ValueError(f"{name} не должен быть пустым")
        if not 0 < self.port < 65536:
            raise ValueError("port должен быть в диапазоне 1..65535")
        if any(not key.strip() for key, _ in self.extra):
            raise ValueError("Ключ параметра подключения не должен быть пустым")

    @property
    def connection_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "host": self.host,
            "port": self.port,
            "dbname": self.database,
            "user": self.user,
        }
        if self.password:
            # Без пароля в строке подключения libpq использует .pgpass
            # или переменные окружения, поэтому пустое значение не передаём.
            kwargs["password"] = self.password
        kwargs.update(dict(self.extra))
        return kwargs

    @property
    def redacted(self) -> str:
        credentials = f"{self.user}:***@" if self.password else f"{self.user}@"
        return (
            f"postgresql://{credentials}"
            f"{self.host}:{self.port}/{self.database}"
        )


def load_settings(env_file: Path = ENV_FILE) -> DatabaseSettings:
    if env_file.exists():
        load_dotenv(env_file, override=False)

    database_url = os.getenv("DATABASE_URL", "").strip()
    if database_url:
        return _settings_from_url(database_url)

    return DatabaseSettings(
        host=os.getenv("POSTGRES_HOST", DEFAULT_HOST).strip(),
        port=_parse_port(os.getenv("POSTGRES_PORT", str(DEFAULT_PORT))),
        database=os.getenv("POSTGRES_DB", DEFAULT_DATABASE).strip(),
        user=os.getenv("POSTGRES_USER", DEFAULT_USER).strip(),
        password=os.getenv("POSTGRES_PASSWORD", DEFAULT_PASSWORD),
    )


def _parse_port(raw_value: str) -> int:
    try:
        return int(raw_value)
    except ValueError as error:
        raise ValueError(
            f"POSTGRES_PORT должен быть числом, получено: {raw_value!r}"
        ) from error


def _settings_from_url(url: str) -> DatabaseSettings:
    try:
        parts = conninfo_to_dict(url)
    except psycopg.ProgrammingError as error:
        raise ValueError(
            "DATABASE_URL не является корректной строкой подключения"
        ) from error

    raw_port = parts.get("port", DEFAULT_PORT)
    return DatabaseSettings(
        host=str(parts.get("host") or DEFAULT_HOST),
        port=_parse_port(str(raw_port)),
        database=str(parts.get("dbname") or DEFAULT_DATABASE),
        user=str(parts.get("user") or DEFAULT_USER),
        password=str(parts.get("password") or ""),
        extra=tuple(
            sorted(
                (key, str(value))
                for key, value in parts.items()
                if key not in _CONNINFO_KEYS
            )
        ),
    )
