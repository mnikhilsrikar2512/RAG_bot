from rag import answer


def main():
    past = []
    while True:
        query = input("\nAsk: ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue
        print("\nAnswer:\n", answer(query, past))
        past.append(query)


if __name__ == "__main__":
    main()
