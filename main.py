from rag import (
    load_pdf,
    split_text,
    create_vector_store,
    ask_question,
)

documents = load_pdf("uploads/sample.pdf")
chunks = split_text(documents)
vector_store = create_vector_store(chunks)

print("✅ Vector Database Ready!")

while True:
    question = input("\nAsk a question (type 'exit' to quit): ")

    if question.lower() == "exit":
        break

    answer = ask_question(vector_store, question)

    print("\nAnswer:\n")
    print(answer)