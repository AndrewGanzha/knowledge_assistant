import json
from pathlib import Path
from typing import Any

from app.api.main import DEMO_CONTEXT, get_service


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "rag-eval-v1.json"
REPORT_PATH = PROJECT_ROOT / "artifacts" / "rag-evaluation-v1.json"


def contains_required_terms(answer: str, groups: list[list[str]]) -> bool:
    normalized = answer.casefold()
    return all(any(term.casefold() in normalized for term in group) for group in groups)


def main() -> None:
    cases: list[dict[str, Any]] = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    service = get_service()
    observations: list[dict[str, Any]] = []

    for case in cases:
        result = service.answer(case["query"], DEMO_CONTEXT)
        actual_document_ids = sorted({source.document_id for source in result.sources})
        expected_document_ids = set(case["relevant_document_ids"])

        status_ok = result.status.value == case["expected_status"]
        if case["expected_status"] == "no_answer":
            sources_ok = not actual_document_ids
        else:
            sources_ok = bool(expected_document_ids & set(actual_document_ids))
        terms_ok = contains_required_terms(result.answer, case["required_term_groups"])
        passed = status_ok and sources_ok and terms_ok

        observation = {
            "id": case["id"],
            "query": case["query"],
            "search_query": result.search_query,
            "expected_status": case["expected_status"],
            "actual_status": result.status.value,
            "actual_document_ids": actual_document_ids,
            "answer": result.answer,
            "status_ok": status_ok,
            "sources_ok": sources_ok,
            "terms_ok": terms_ok,
            "passed": passed,
            "rewrite_input_tokens": result.rewrite_input_tokens,
            "rewrite_output_tokens": result.rewrite_output_tokens,
            "answer_input_tokens": result.input_tokens,
            "answer_output_tokens": result.output_tokens,
        }
        observations.append(observation)

        print(f"{case['id']}: {'успешно' if passed else 'ошибка'}")
        print("  Вопрос:", case["query"])
        print("  Поиск:", result.search_query)
        print("  Статус:", result.status.value)
        print("  Источники:", ", ".join(actual_document_ids) or "нет")
        print("  Проверки:", f"status={status_ok}, sources={sources_ok}, terms={terms_ok}")
        print()

    passed_count = sum(observation["passed"] for observation in observations)
    report = {
        "case_count": len(observations),
        "passed_count": passed_count,
        "pass_rate": passed_count / len(observations),
        "observations": observations,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Успешно: {passed_count} из {len(observations)}")
    print(f"Доля успешных проверок: {report['pass_rate']:.2%}")
    print("Отчёт:", REPORT_PATH)


if __name__ == "__main__":
    main()