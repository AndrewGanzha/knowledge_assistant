# Knowledge Assistant

База знаний с семантическим поиском: документы извлекаются и режутся на
фрагменты, фрагменты превращаются в векторы локальной моделью эмбеддингов и
хранятся в PostgreSQL с расширением [pgvector](https://github.com/pgvector/pgvector).

## Требования

- Python 3.12 и [uv](https://docs.astral.sh/uv/)
- Docker с Docker Compose

## Настройки

В корне проекта лежат два файла:

- `.env.example` — образец с заглушкой вместо пароля, его можно коммитить;
- `.env` — настоящие настройки, он в `.gitignore`.

```
DATABASE_URL=postgresql+psycopg://knowledge_app:replace-with-password@127.0.0.1:5432/knowledge_assistant
```

Части адреса: `postgresql+psycopg` — тип базы и драйвер Psycopg 3,
`knowledge_app` — пользователь приложения, значение после двоеточия — его
пароль, `127.0.0.1:5432` — адрес и порт сервера, `knowledge_assistant` — база.

Настройки читает `app/config.py`: `load_settings()` загружает `.env` и
останавливает работу с понятным сообщением, если `DATABASE_URL` не заполнен.

## Запуск базы данных

```powershell
docker compose up -d
uv sync
```

Контейнер `pgvector/pgvector:pg17` слушает только `127.0.0.1:5432`, данные
хранятся в томе `postgres-data`.

Внутри базы должны быть пользователь приложения и расширение `vector`.
Контейнер создаёт администратора `knowledge` и базу `knowledge_assistant`;
остальное достаточно выполнить один раз из-под администратора:

```powershell
docker compose exec postgres psql -U knowledge -d knowledge_assistant
```

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE ROLE knowledge_app LOGIN PASSWORD 'пароль-из-.env';
GRANT CONNECT ON DATABASE knowledge_assistant TO knowledge_app;
ALTER DATABASE knowledge_assistant OWNER TO knowledge_app;
ALTER SCHEMA public OWNER TO knowledge_app;
```

Пользователь приложения — владелец базы и схемы `public`, поэтому таблицы он
сможет создавать сам.

## Проверка подключения

```powershell
uv run python -m scripts.check_database
```

```
База: knowledge_assistant
Пользователь: knowledge_app
pgvector: 1.0.0
```

Сценарий выполняет один запрос через `engine`. Версия `pgvector` зависит от
образа и может отличаться. Если появилось сообщение о расширении `vector`,
значит соединение установлено, но `CREATE EXTENSION vector` выполнили в другой
базе.

## Как устроено подключение

| Файл                          | Роль                                                     |
| ----------------------------- | -------------------------------------------------------- |
| `app/config.py`               | `Settings` и `load_settings()` — единственное чтение `.env` |
| `app/database/connection.py`  | `engine` с пулом соединений и `SessionFactory` для сессий |
| `scripts/check_database.py`   | проверка подключения одним запросом                      |

`engine` запоминает настройки и управляет пулом: настоящее соединение
открывается при первом `engine.connect()` или при запросе через сессию.
`pool_pre_ping=True` проверяет соединение из пула и заменяет его, если сервер
уже закрыл старое. `SessionFactory` создаёт сессии SQLAlchemy: сессия объединяет
связанные запросы и изменения в одну транзакцию.

## Обслуживание

```powershell
docker compose logs -f postgres              # логи БД
docker compose exec postgres psql -U knowledge -d knowledge_assistant
docker compose stop                          # остановить, данные сохранятся
docker compose down                          # удалить контейнер, том остаётся
docker compose down -v                       # удалить и данные
```

После `docker compose down -v` повторите создание пользователя и расширения из
раздела «Запуск базы данных».
