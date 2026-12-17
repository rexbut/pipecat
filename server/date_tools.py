"""Calendar tools: the weekday of a future date, to answer "what day will it be in 40 days?"."""

from datetime import date, timedelta

from pipecat.services.llm_service import FunctionCallParams

from reminders import MONTHS, WEEKDAYS, now

MAX_DAYS = 36500  # 100 years


def _describe(day: date) -> dict:
    """A date as the bot says it: weekday name, date and ISO form."""
    return {
        "jour": WEEKDAYS[day.weekday()],
        "date": f"{day.day} {MONTHS[day.month - 1]} {day.year}",
        "date_iso": day.isoformat(),
    }


async def jour_dans_n_jours(params: FunctionCallParams, jours: int):
    """Give the weekday and date that falls a given number of days from today.

    Args:
        jours: Number of days from today, e.g. 10 for "in 10 days", 14 for "in two weeks".
    """
    if jours < 0 or jours > MAX_DAYS:
        await params.result_callback({"erreur": "le nombre de jours doit être entre 0 et 36500"})
        return
    await params.result_callback(_describe(now().date() + timedelta(days=jours)))


async def jour_de_la_semaine(params: FunctionCallParams, date_iso: str):
    """Give the weekday of a given calendar date.

    Args:
        date_iso: The date in YYYY-MM-DD format, e.g. "2027-03-14".
    """
    try:
        day = date.fromisoformat(date_iso.strip())
    except ValueError:
        await params.result_callback({"erreur": "date invalide, format attendu AAAA-MM-JJ"})
        return
    await params.result_callback(_describe(day))


DATE_TOOLS = [jour_dans_n_jours, jour_de_la_semaine]
