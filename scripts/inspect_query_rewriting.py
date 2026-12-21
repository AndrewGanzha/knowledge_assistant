from app.rag.rewriter import ProxyAPIQueryRewriter


QUERIES = (
    "когда вернут денги после атмены заказа?",
    "как поменять мыло в лк?",
    "где трек после отправки?",
    "я вчера отменил заказ, потом закрыл приложение, а сегодня денег всё ещё нет — сколько их ждать?",
    "не отменяйте заказ AB-2048, мне нужно только поменять адрес доставки",
    "Можно ли вернуть товар надлежащего качества?",
    "А адрес?",
)


def main() -> None:
    rewriter = ProxyAPIQueryRewriter.from_env()
    for query in QUERIES:
        result = rewriter.rewrite(query)
        print("Исходный вопрос:", result.original_query)
        print("Поисковый запрос:", result.search_query)
        print("Изменён:", "да" if result.changed else "нет")
        print("Токены:", result.input_tokens, "входных;", result.output_tokens, "выходных")
        print()


if __name__ == "__main__":
    main()