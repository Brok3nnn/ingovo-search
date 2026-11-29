"""Output language for model-written prose.

Every prompt in the recommender is authored in Hungarian, because Hungarian is
the source language of the product and of the listing data. The *reader*,
however, may be on any of the ten site locales, and free prose (search
rationales, hero narratives, the listing analysis, the chat answers) cannot be
localised by the runtime DOM translator the way UI labels are — the model has to
write it in the reader's language in the first place.

This module is the single place that knows which locales that covers. The parser,
narrator and rerank prompts (`parser_prompt.py`, `narrator_prompt.py`,
`rerank_prompt.py`) read the table below and phrase their own language directive.

Unknown locales fall back to Hungarian in each of them rather than raising: prose
in the source language is a far better failure mode than a 500 on the search path.
"""

from __future__ import annotations

from typing import Final

#: Site locale → the Hungarian name of that language, as used inside the prompts.
OUTPUT_LANGUAGES: Final[dict[str, str]] = {
    "hu": "magyar",
    "en": "angol",
    "de": "német",
    "ro": "román",
    "hr": "horvát",
    "sk": "szlovák",
    "sl": "szlovén",
    "cs": "cseh",
    "bg": "bolgár",
    "pl": "lengyel",
}

DEFAULT_OUTPUT_LOCALE: Final = "hu"
