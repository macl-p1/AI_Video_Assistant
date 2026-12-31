import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from core.vector_store import (
    COLLECTION_NAME,
    build_vector_store,
    get_retriever,
    is_indexed,
    load_vector_store,
)


def get_llm():
    return ChatOpenAI(
        model="gpt-5.4-mini", api_key=os.getenv("OPENAI_API_KEY"), temperature=0.3
    )


def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])


SYSTEM_PROMPT = """You are an expert meeting assistant. Answer the user's question 
based ONLY on the meeting transcript context provided below.

If the answer is not found in the context, say: 
"I could not find this information in the meeting transcript."

Always be concise and precise. If quoting someone, mention it clearly.

Context from meeting transcript:
{context}"""


def _chain_from_store(vector_store):
    """Build the full LCEL RAG pipeline on top of an indexed transcript."""
    retriever = get_retriever(vector_store, k=4)
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", "{question}")]
    )

    return (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | get_llm()
        | StrOutputParser()
    )


def build_rag_chain(transcript: str, collection_name: str = COLLECTION_NAME):
    """Index a transcript and return a chain that answers questions about it."""
    return _chain_from_store(build_vector_store(transcript, collection_name))


def load_rag_chain(collection_name: str = COLLECTION_NAME):
    """Return a chain over an already indexed transcript.

    Raises:
        ValueError: If nothing has been indexed under collection_name.
    """
    vector_store = load_vector_store(collection_name)
    if not is_indexed(vector_store):
        raise ValueError(f"No indexed transcript found in '{collection_name}'")
    return _chain_from_store(vector_store)


def ask_question(rag_chain, question: str) -> str:
    print(f"Question : {question}")
    answer = rag_chain.invoke(question)
    print(f"answer :{answer}")
    return answer
