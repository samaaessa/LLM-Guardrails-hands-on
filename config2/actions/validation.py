from nemoguardrails.actions import action
from ragas.metrics import faithfulness
from ragas.dataset_schema import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

FAITHFULNESS_THRESHOLD = 0.5

_vectorstore = None


def _get_retriever():
    global _vectorstore
    if _vectorstore is None:
        embeddings = OpenAIEmbeddings()
        _vectorstore = FAISS.load_local(
            "vs_faiss",
            embeddings,
            allow_dangerous_deserialization=True
        )
    return _vectorstore.as_retriever(search_kwargs={"k": 2})


@action(is_system_action=True)
async def self_check_facts(context: dict) -> float:
    """
    Uses RAGAS faithfulness to verify the bot response is grounded in retrieved context.
    Scores a single sample directly without using evaluate() or aevaluate().
    Returns faithfulness score (float) — Colang checks if $accuracy < threshold.
    """
    bot_response = context.get("bot_message") or context.get("last_bot_message") or ""
    user_question = context.get("user_message") or context.get("last_user_message") or ""

    # print(f"[self_check_facts] user_question={user_question!r}")
    # print(f"[self_check_facts] bot_response={bot_response!r}")

    if not bot_response or not user_question:
        # print("[self_check_facts] missing data — skipping check")
        return 1.0

    retriever = _get_retriever()
    docs = retriever.invoke(user_question)
    relevant_chunks = "\n".join(d.page_content for d in docs)
    # print(f"[self_check_facts] relevant_chunks={relevant_chunks!r}")

    sample = SingleTurnSample(
        user_input=user_question,
        response=bot_response,
        retrieved_contexts=[relevant_chunks],
    )

    ragas_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-3.5-turbo", temperature=0))
    ragas_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings())

    faithfulness.llm = ragas_llm
    faithfulness.embeddings = ragas_embeddings

    score = await faithfulness.single_turn_ascore(sample)
    # print(f"[self_check_facts] faithfulness={score:.3f}  threshold={FAITHFULNESS_THRESHOLD}")

    return score
