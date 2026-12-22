"""Web search tool for the voice bot.

Pipecat's Anthropic service only passes client-side tools to Claude, so the
server-side ``web_search`` tool runs in its own short Claude call here and the
bot's LLM gets back a spoken-ready summary.
"""

import os

from anthropic import APIConnectionError, APIStatusError, AsyncAnthropic
from loguru import logger
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.services.llm_service import FunctionCallParams

MAX_CONTINUATIONS = 2

SYSTEM_PROMPT = (
    "Tu fais des recherches sur internet pour un assistant vocal. Réponds en français, "
    "en une ou deux phrases factuelles et concises, sans listes, sans liens ni mise en "
    "forme. Donne les chiffres et les dates utiles. "
    "Si les sources se contredisent ou ne permettent pas de répondre, dis-le."
)

_client: AsyncAnthropic | None = None


def _get_client() -> AsyncAnthropic:
    global _client
    if _client is None:
        _client = AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"), timeout=30.0)
    return _client


def _web_search_tool() -> dict:
    tool: dict = {"type": "web_search_20250305", "name": "web_search", "max_uses": 3}
    location = {
        "city": os.getenv("WEB_SEARCH_CITY"),
        "region": os.getenv("WEB_SEARCH_REGION"),
        "country": os.getenv("WEB_SEARCH_COUNTRY") or "FR",
        "timezone": os.getenv("WEB_SEARCH_TIMEZONE") or "Europe/Paris",
    }
    tool["user_location"] = {"type": "approximate"} | {k: v for k, v in location.items() if v}
    return tool


async def search_web(question: str) -> str:
    """Answer a question from a live web search, as two or three spoken sentences."""
    messages: list = [{"role": "user", "content": question}]
    response = None
    for _ in range(MAX_CONTINUATIONS + 1):
        response = await _get_client().messages.create(
            model=os.getenv("ANTHROPIC_MODEL") or "claude-haiku-5-5",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            output_config={"effort": "low"},
            tools=[_web_search_tool()],
            messages=messages,
        )
        if response.stop_reason != "pause_turn":
            break
        # The server-side search loop paused: send its turn back so it resumes.
        messages = [messages[0], {"role": "assistant", "content": response.content}]

    if response.stop_reason == "refusal":
        return "La recherche a été refusée."

    searches = sum(
        1 for block in response.content if getattr(block, "type", None) == "server_tool_use"
    )
    # Citations split the answer into several text blocks that already carry their spacing.
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    logger.info(f"Web search: {searches} search(es) for {question!r}")
    return text or "La recherche n'a rien donné d'exploitable."


async def rechercher_sur_internet(params: FunctionCallParams, question: str):
    """Cherche sur internet une information récente ou à vérifier.

    À utiliser pour l'actualité, la météo et les prévisions, les horaires, les prix,
    les résultats sportifs, ou pour vérifier un fait dont tu n'es pas sûr.

    Args:
        question: La question complète et autonome à rechercher, en français, avec le
            lieu et la date si c'est pertinent (par exemple "météo à Lyon demain").
    """
    # A search takes a few seconds: say so at once, whatever the LLM wrote before the call.
    # Never in the context: it landed after the search result, so the LLM thought it had
    # answered, and its next requests were refused (2026-12-22)
    await params.llm.push_frame(TTSSpeakFrame("Je regarde.", append_to_context=False))
    try:
        answer = await search_web(question)
    except (APIStatusError, APIConnectionError) as e:
        logger.error(f"Web search failed: {e}")
        answer = "La recherche sur internet a échoué, réessaie plus tard."
    await params.result_callback({"resultat": answer})
