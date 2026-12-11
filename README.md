# Knowledge Assistant

База знаний с семантическим поиском: документы извлекаются и режутся на
фрагменты, фрагменты превращаются в векторы локальной моделью эмбеддингов и
хранятся в PostgreSQL с расширением [pgvector](https://github.com/pgvector/pgvector).
Поиск выполняется по косинусной близости с учётом групп доступа.

## Требования

- Python 3.12 и [uv](https://docs.astral.sh/uv/)
- Docker с Docker Compose

## Запуск базы данных

```powershell
docker compose up -d
uv sync
```

Контейнер `pgvector/pgvector:pg17` публикует порт только на `127.0.0.1:5432`,
данные лежат в томе `postgres-data`. Расширение `vector`, таблицы и индексы
создаются автоматически при первом подключении из приложения
(`app/db/connection.py`, схема — `app/db/schema.sql`).

## Подключение в коде

```python
from app.db.settings import load_settings
from app.db.store import PostgresKnowledgeCatalog
from app.embeddings.local import LocalEmbeddingProvider
from app.knowledge.models import AccessContext

provider = LocalEmbeddingProvider()
catalog = PostgresKnowledgeCatalog(
    load_settings(),
    expected_dimension=provider.config.dimension,
    vector_space_id=provider.config.vector_space_id,
)

catalog.upsert(document)  # документ из app.knowledge.fingerprints.build_knowledge_document

hits = catalog.search(
    provider.embed_query("как вернуть товар"),
    AccessContext(groups=frozenset({"support"})),
    limit=3,
)
for hit in hits:
    print(hit.document_id, hit.score, hit.text[:80])
```

`PostgresKnowledgeCatalog` повторяет публичный интерфейс
`InMemoryKnowledgeCatalog` (`upsert`, `visible_documents`, `visible_chunks`,
`document_count`, `chunk_count`) и добавляет `search` по векторам, поэтому
хранилище можно менять, не переписывая конвейер обработки документов.

## Переменные окружения

Настройки читаются из `.env` в корне проекта (файл в `.gitignore`). Скопируйте
`.env.example` в `.env` и поменяйте значения при необходимости; без `.env`
используются значения по умолчанию, совпадающие с `compose.yaml`.

| Переменная          | Назначение                                     | По умолчанию          |
| ------------------- | ---------------------------------------------- | --------------------- |
| `POSTGRES_DB`       | имя базы                                       | `knowledge_assistant` |
| `POSTGRES_USER`     | пользователь                                   | `knowledge`           |
| `POSTGRES_PASSWORD` | пароль                                         | `knowledge`           |
| `POSTGRES_HOST`     | хост для приложения                            | `127.0.0.1`           |
| `POSTGRES_PORT`     | порт на хосте и в строке подключения           | `5432`                |
| `DATABASE_URL`      | полная строка подключения вместо `POSTGRES_*`  | не задана             |

Те же переменные использует `docker compose` для контейнера, поэтому порт и
учётные данные меняются в одном месте. Дополнительные параметры строки
подключения (`sslmode`, `connect_timeout` и т.п.) передаются в libpq как есть.

| Файл                        | Роль                                                     |
| --------------------------- | -------------------------------------------------------- |
| `compose.yaml`              | контейнер `pgvector/pgvector:pg17`, том и healthcheck     |
| `app/db/settings.py`        | чтение `.env` и сборка параметров подключения             |
| `app/db/connection.py`      | соединение, регистрация типа `vector`, применение схемы   |
| `app/db/schema.sql`         | идемпотентная схема: расширение, таблицы, индексы         |
| `app/db/store.py`           | `PostgresKnowledgeCatalog` — запись и поиск               |

## Схема данных

- `documents` — документ: заголовок, путь, хеш содержимого, отпечаток
  обработки, тип источника и `allowed_groups` (группы доступа).
- `chunks` — фрагмент: текст, позиция, заголовок раздела, версия стратегии
  нарезки, идентификатор векторного пространства и `embedding vector(312)`.
- `chunks.allowed_groups` дублирует группы документа намеренно: фильтр доступа
  должен проверяться в том же сканировании, что и векторный индекс, иначе
  планировщик сначала фильтрует документы и теряет возможность использовать
  HNSW. Копия синхронизируется единственным путём записи — `upsert`.
- `chunks_embedding_hnsw_idx` — HNSW-индекс по косинусной близости
  (`vector_cosine_ops`), векторы модели нормализованы.
- `(document_id, position)` уникален, повторная запись документа атомарно
  заменяет его фрагменты.

`upsert` возвращает статус `created` / `unchanged` / `replaced`: документ не
переписывается, если совпали отпечаток обработки и метаданные.

## Поиск

Оценка результата — косинусная близость `1 - (embedding <=> запрос)`, та же
величина, что возвращает `InMemorySearch` для нормализованных векторов, поэтому
результаты двух реализаций сопоставимы. Порог `min_score` применяется до
`LIMIT`, как в `InMemorySearch`.

Фильтр доступа повторяет `DocumentAccessPolicy.can_read`: документ без групп
виден всем, иначе нужна хотя бы одна общая группа. Условие продублировано в SQL
(`app/db/store.py`) — при изменении политики обновите и его.

Поиск сравнивает только фрагменты одного векторного пространства
(`chunks.vector_space_id`), поэтому векторы разных моделей не могут случайно
попасть в одну выдачу.

Для каждого поиска включается `hnsw.iterative_scan = strict_order` (pgvector
0.8+): индекс продолжает сканирование, пока фильтр доступа не наберёт нужное
число строк, и сохраняет порядок по расстоянию. На старых версиях расширения
настройка не выставляется, поиск остаётся корректным, но может вернуть меньше
позиций. На небольших наборах планировщик сам выбирает точное сканирование —
это корректно и быстро; HNSW подключается по мере роста таблицы `chunks`.

## Смена модели эмбеддингов

Размерность колонки `chunks.embedding` связана с выбранной моделью
(`SELECTED_EMBEDDING_MODEL` в `app/embeddings/models.py`, сейчас
`rubert-tiny2`, 312 измерений). Каталог при создании сверяет их и завершается
с понятной ошибкой при расхождении; запись фрагментов из другого векторного
пространства тоже отклоняется.

Переход на модель с другой размерностью (`e5-small`, 384 измерения):

```sql
DELETE FROM chunks;
ALTER TABLE chunks ALTER COLUMN embedding TYPE vector(384);
REINDEX INDEX chunks_embedding_hnsw_idx;
```

Затем поменяйте `SELECTED_EMBEDDING_MODEL`, обновите `vector(N)` в
`app/db/schema.sql` и заново загрузите все документы: векторы другого
пространства несопоставимы, а поиск видит только фрагменты своего пространства.

## Обслуживание

```powershell
docker compose logs -f postgres              # логи БД
docker compose exec postgres psql -U knowledge -d knowledge_assistant
docker compose stop                          # остановить, данные сохранятся
docker compose down                          # удалить контейнер, том остаётся
docker compose down -v                       # удалить и данные
```

## Если что-то не работает

- `Не удалось подключиться к PostgreSQL` — контейнер не запущен или порт занят:
  `docker compose ps`, при занятом порте смените `POSTGRES_PORT`.
- `Схема БД не совпадает ...` — размерность модели и колонки не совпадают,
  см. раздел «Смена модели эмбеддингов».
- `Не хватает прав на установку расширения vector` — пользователь БД не может
  выполнить `CREATE EXTENSION`; используйте пользователя-владельца базы.
- Первое заполнение дольше остальных: загружается модель эмбеддингов
  (для `rubert-tiny2` нужен доступ к Hugging Face или уже заполненный кеш).

## Вариант без базы данных

`scripts/inspect_knowledge_catalog.py` по-прежнему работает на
`InMemoryKnowledgeCatalog` — удобно сравнивать поведение и отлаживать
конвейер без контейнера.
