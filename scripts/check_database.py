from sqlalchemy import text

from app.database.connection import engine


def main() -> None:
    query = text(
        """
        SELECT
            current_database() AS database_name,
            current_user AS user_name,
            extversion AS vector_version
        FROM pg_extension
        WHERE extname = 'vector'
        """
    )

    with engine.connect() as connection:
        row = connection.execute(query).mappings().one_or_none()

    if row is None:
        raise RuntimeError("Расширение vector не включено в текущей базе")

    print(f"База: {row['database_name']}")
    print(f"Пользователь: {row['user_name']}")
    print(f"pgvector: {row['vector_version']}")


if __name__ == "__main__":
    main()
