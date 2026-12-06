import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, InvalidOperation

from babel import Locale
from babel.numbers import NumberFormatError, get_decimal_symbol, parse_decimal

SMALL_COUNT = 10

_MINUS_SIGN = chr(0x2212)
_SIGNS = "-+" + _MINUS_SIGN
_GROUP_SPACES = " " + chr(0xA0) + chr(0x202F)
_NUMBER = re.compile(
    rf"(?<![\w.,])[{re.escape(_SIGNS)}]?(?:\d{{1,3}}(?:[{_GROUP_SPACES}]\d{{3}})+|\d+)(?:[.,]\d+)*"
)
_PLAIN = re.compile(r"\d+(?:\.\d+)?")
_SPACES = str.maketrans("", "", _GROUP_SPACES)


@dataclass(frozen=True)
class Reading:
    value: Decimal
    decimals: int


@dataclass(frozen=True)
class CitedNumber:
    text: str
    readings: tuple[Reading, ...]


def extract_numbers(text: str, language: str) -> list[CitedNumber]:
    """Numbers written in the text, each with every way it can be read.

    A token like '4,800' is 4.8 in French and 4800 in English, and figures copied from raw
    tables use a dot whatever the language, so both readings are kept.
    """
    locale = Locale.parse(language.replace("-", "_"))
    decimal_symbol = get_decimal_symbol(locale)
    numbers = []
    for match in _NUMBER.finditer(text):
        token = match.group()
        digits = token.lstrip(_SIGNS).translate(_SPACES)
        readings = {_plain(digits), _localized(digits, locale, decimal_symbol)} - {None}
        if readings:
            numbers.append(CitedNumber(token, tuple(reading for reading in readings if reading)))
    return numbers


def check_text(
    text: str,
    context: list[str],
    language: str,
    max_chars: int | None,
    identifiers: Sequence[str] = (),
) -> list[str]:
    """Problems that make a generated text unacceptable, as feedback the model can act on."""
    if not text.strip():
        return ["The text is empty."]
    allowed = allowed_values(context, language)
    unknown = [
        number.text
        for number in extract_numbers(text, language)
        if not any(supported(reading, allowed) for reading in number.readings)
    ]
    problems = []
    if unknown:
        listed = ", ".join(dict.fromkeys(unknown))
        problems.append(
            f"These numbers are not in the provided figures: {listed}. "
            "Use only the figures you were given, written exactly as provided."
        )
    leaked = [name for name in identifiers if _written(name, text)]
    if leaked:
        problems.append(
            f"These identifiers must not appear in the text: {', '.join(leaked)}. "
            "Describe the figures in plain words."
        )
    if max_chars is not None and len(text) > max_chars:
        problems.append(f"The text has {len(text)} characters; the limit is {max_chars}.")
    return problems


def _written(identifier: str, text: str) -> bool:
    # Names without an underscore ("revenue", "month") are ordinary words a text may use.
    if "_" not in identifier:
        return False
    return re.search(rf"(?<!\w){re.escape(identifier)}(?!\w)", text, re.IGNORECASE) is not None


def allowed_values(context: Sequence[str], language: str) -> list[Decimal]:
    return [
        reading.value
        for chunk in context
        for number in extract_numbers(chunk, language)
        for reading in number.readings
    ]


def is_small_count(number: CitedNumber) -> bool:
    return all(
        reading.decimals == 0 and reading.value <= SMALL_COUNT for reading in number.readings
    )


def supported(reading: Reading, allowed: list[Decimal]) -> bool:
    """A cited number is supported by a figure it equals once rounded to the cited precision."""
    if reading.decimals == 0 and reading.value <= SMALL_COUNT:
        return True
    return any(rounds_to(reading, value) for value in allowed)


def rounds_to(reading: Reading, value: Decimal) -> bool:
    """Whether a figure reads as the cited number once rounded to the cited precision."""
    step = Decimal(1).scaleb(-reading.decimals)
    return any(
        abs(value).quantize(step, rounding=rounding) == reading.value
        for rounding in (ROUND_HALF_UP, ROUND_HALF_EVEN)
    )


def _plain(digits: str) -> Reading | None:
    if not _PLAIN.fullmatch(digits):
        return None
    _, _, fraction = digits.partition(".")
    return Reading(Decimal(digits), len(fraction))


def _localized(digits: str, locale: Locale, decimal_symbol: str) -> Reading | None:
    try:
        value = parse_decimal(digits, locale=locale)
    except (NumberFormatError, InvalidOperation):
        return None
    _, separator, fraction = digits.rpartition(decimal_symbol)
    return Reading(value, len(fraction) if separator else 0)
