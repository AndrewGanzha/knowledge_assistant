from pathlib import Path

from docx import Document


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "source_documents" / "delivery-faq.docx"


def main() -> None:
    document = Document()
    document.add_heading("Вопросы о доставке", level=1)
    document.add_paragraph(
        "Дата доставки зависит от региона и показывается "
        "при оформлении заказа."
    )
    document.add_paragraph(
        "После отправки покупатель получает номер отслеживания."
    )

    document.add_heading("Изменение адреса", level=2)
    document.add_paragraph(
        "Изменить адрес можно до передачи заказа перевозчику."
    )
    document.add_paragraph(
        "Откройте заказ в личном кабинете.",
        style="List Bullet",
    )
    document.add_paragraph(
        "Проверьте доступность кнопки изменения адреса.",
        style="List Bullet",
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUTPUT_PATH)
    print(f"DOCX создан: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()