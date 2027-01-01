from rag import answer


def main():
    history = []
    while True:
        query = input("\nAsk: ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue
        reply = answer(query, history)
        print("\nAnswer:\n", reply)
        history += [{"role": "user", "content": query}, {"role": "assistant", "content": reply}]


if __name__ == "__main__":
    main()
