import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI


REWRITE_INSTRUCTIONS = (
    "Подготовь один запрос для поиска по базе знаний интернет-магазина. "
    "Исправь явные опечатки, раскрой понятные сокращения и замени разговорные слова "
    "нейтральными формулировками. Сохрани исходный смысл, отрицания, числа, названия, "
    "артикулы и другие идентификаторы. Не отвечай на вопрос и не добавляй факты, которых "
    "нет в исходном тексте. Если запрос уже понятен или его нельзя уточнить без догадок, "
    "верни его без изменений. Верни только одну строку поискового запроса без пояснений."
)


@dataclass(frozen=True, slots=True)
class RewriteResult:
    original_query: str
    search_query: str
    changed: bool
    model: str
    input_tokens: int | None
    output_tokens: int | None


class ProxyAPIQueryRewriter:
    def __init__(
        self,
        api_key: str,
        *,
        model: str = "openai/gpt-6-luna",
        base_url: str = "https://api.proxyapi.ru/v1",
    ) -> None:
        if not api_key.strip():
            raise ValueError("Не заполнен ключ ProxyAPI")
        self._model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0, max_retries=0)

    @classmethod
    def from_env(cls) -> "ProxyAPIQueryRewriter":
        load_dotenv()
        api_key = os.getenv("PROXYAPI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Заполните PROXYAPI_API_KEY в файле .env")
        return cls(
            api_key,
            model=os.getenv("RAG_MODEL", "openai/gpt-6-luna"),
            base_url=os.getenv("PROXYAPI_BASE_URL", "https://api.proxyapi.ru/v1"),
        )

    def rewrite(self, query: str) -> RewriteResult:
        original_query = " ".join(query.split())
        if not original_query:
            raise ValueError("Вопрос не должен быть пустым")

        response = self._client.responses.create(
            model=self._model,
            instructions=REWRITE_INSTRUCTIONS,
            input=f"Запрос пользователя:\n{original_query}",
            max_output_tokens=300,
        )
        search_query = " ".join(response.output_text.split())
        if response.status != "completed" or not search_query:
            raise RuntimeError("Модель не вернула поисковый запрос")
        if len(search_query) > 500:
            raise RuntimeError("Переписанный запрос оказался слишком длинным")

        usage = response.usage
        return RewriteResult(
            original_query=original_query,
            search_query=search_query,
            changed=search_query.casefold() != original_query.casefold(),
            model=response.model,
            input_tokens=usage.input_tokens if usage else None,
            output_tokens=usage.output_tokens if usage else None,
        )