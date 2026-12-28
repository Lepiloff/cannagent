"""Conservative name lookups. Similarity can suggest a spelling, never select a card."""
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import unicodedata


@dataclass(frozen=True)
class NameRequest:
    name: str
    explicit: bool = False
    flavor: str | None = None
    category: str | None = None


# A generic question like "what is CBD?" is not an explicit strain lookup.
_INTRO = re.compile(
    r"^(?:tell me about|what is|what's|do you know|cu[eé]ntame (?:sobre|de)|"
    r"qu[eé] es|conoces|h[aá]blame de) ", re.I,
)
_LABEL = re.compile(
    r"^(?:(?:the|a|an|la|una) )?(?:(?P<en>hybrid|indica|sativa) )?"
    r"(?:strain|variedad|cepa)(?: (?P<es>h[ií]brida|[ií]ndica|sativa))?"
    r"(?: (?:called|named|llamada))? ", re.I,
)
_FLAVOR = re.compile(
    r"(?P<name>.+?) (?:with (?:a )?(?P<en>[\w-]+(?: [\w-]+)?) flavou?r|"
    r"con sabor a (?P<es>[\w-]+(?: [\w-]+)?))", re.I,
)
# Leave requests with constraints, comparison, or conversational intent to the analyzer.
_INTENT = re.compile(
    r"\b(?:and|or|y|o|vs|versus|compare|compara|with|without|avoid|except|sin|con|no|not|"
    r"like|similar|other|more|first|second|one|that|this|these|which|who|why|where|how|"
    r"show|want|need|suggest|recommend|busco|quiero|dame|como|cu[aá]l|para|for|from|"
    r"i|you|me|my|is|are|can|does|do|de|del|el|la|las|un|una|es|que|the|a|an|"
    r"strains?|cepas?|variedad(?:es)?|cannabis|marijuana|marihuana|thc|cbd|cbg|"
    r"indicas?|sativas?|hybrids?|h[ií]bridas?|effects?|flavou?rs?|sabor|efectos?|"
    r"potency|genetics|terpenes?|terpenos?|benefits?|gen[eé]tica|potencia|beneficios?)\b", re.I,
)
_DESCRIPTORS = {"sleep", "sueño", "dormir", "fruity", "chocolate", "mouth", "calm", "quiet", "energy",
                "relaxing", "stress", "sabor", "weather", "relaxation", "relajarse", "relajarme"}


def name_request(query: str) -> NameRequest | None:
    """Parse only a complete short name or a narrowly defined EN/ES template."""
    if len(query) > 100:
        return None
    text = " ".join(query.strip(" ¿?¡!.").split())
    text = _INTRO.sub("", text)
    label = _LABEL.match(text)
    category = None
    if label:
        category = label["en"] or label["es"]
        if category:
            category = {"híbrida": "Hybrid", "hibrida": "Hybrid", "índica": "Indica"}.get(
                category.lower(), category.capitalize()
            )
        text = text[label.end():]
    suffix = text.lower().endswith(" strain")
    if suffix:
        text = text[:-7]
    spec = _FLAVOR.fullmatch(text)
    flavor = None
    if spec:
        flavor = spec["en"] or spec["es"]
        text = spec["name"]
    text = text.strip("\"'“”")
    if (len(text.split()) > 5 or not re.fullmatch(r"[\w#][\w #’'.-]*", text) or "_" in text
            or text.casefold() in _DESCRIPTORS
            or _INTENT.search(text) or (flavor and _INTENT.search(flavor))
            or not any(c.isalpha() for c in text)):
        return None
    return NameRequest(text, bool(label or suffix), flavor, category)


def preserve_number(query: str, extracted: str) -> str:
    """Keep a literal numbered name if the analyzer only returned its base."""
    request = name_request(query)
    if request and re.fullmatch(re.escape(extracted.strip()) + r"\s+#?\d+", request.name, re.I):
        return request.name
    return extracted


def _key(value: str) -> str:
    text = unicodedata.normalize("NFKD", value.casefold())
    return " ".join(re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c))))


def suggestions(term: str, candidates: list[str]) -> list[str]:
    """Prefer a close spelling to a whole-word fragment. Broad fragments are ambiguous."""
    key = _key(term)
    digits = re.findall(r"\d+", key)
    close, partial = [], []
    for name in dict.fromkeys(candidates):
        other = _key(name)
        if re.findall(r"\d+", other) != digits:
            continue
        if f" {key} " in f" {other} " and key != other:
            partial.append(name)
        else:
            score = SequenceMatcher(None, key, other).ratio()
            if score >= (.82 if len(key) >= 12 else .84):
                close.append((score, name))
    if close:
        close.sort(key=lambda pair: -pair[0])
        return [name for score, name in close if score >= close[0][0] - .04][:3]
    return partial if len(partial) <= 3 else []


def shared_prefix(term: str, candidates: list[str]) -> str | None:
    """A probable misspelling of a shared first word is not a match for the full name."""
    words = _key(term).split()
    if len(words) != 2 or len(words[0]) < 6 or re.search(r"\d", term):
        return None
    prefixes = Counter(name.split()[0] for name in set(candidates) if len(name.split()) > 1)
    matches = {word for word, count in prefixes.items() if count >= 2
               and SequenceMatcher(None, words[0], _key(word)).ratio() >= .88}
    return matches.pop() if len(matches) == 1 else None


def confirmation(query: str, names: list[str]) -> str | None:
    """Return an exact choice, an empty string for ambiguity, or None for a new query."""
    reply = query.casefold().strip(" ¡!.,?")
    if reply in {"yes", "yes please", "sí", "si", "sí por favor"}:
        return names[0] if len(names) == 1 else ""
    choices = (("the first", "the first one", "la primera"),
               ("the second", "the second one", "la segunda"),
               ("the third", "the third one", "la tercera"))
    for index, words in enumerate(choices):
        if reply in words:
            return names[index] if index < len(names) else ""
    for name in names:
        if reply == name.casefold():
            return name
    return None


def name_clarification(language: str, *, options: list[str] | None, prefix: str | None,
                       repeated: bool, numbered: bool) -> str:
    es = language == "es"
    if options:
        names = ", ".join(options)
        text = (f"¿Te refieres a {names}?" if es else f"Did you mean {names}?")
        if len(options) > 1:
            text += " Escribe el nombre completo." if es else " Type the full name."
    elif prefix:
        text = (
            f"No encontré ese nombre exacto. Varias variedades empiezan por «{prefix}». "
            "¿Puedes confirmar el nombre completo?"
            if es else
            f"I couldn't find that exact name. Several strains start with “{prefix}”. "
            "Can you confirm the full name?"
        )
    elif repeated:
        text = (
            "Sigo sin encontrar una coincidencia. Puedes confirmar la ortografía o buscar por sabor o efecto."
            if es else
            "I still can’t find a match. You can confirm the spelling or search by flavor or effect."
        )
    elif numbered:
        text = (
            "No encontré una coincidencia exacta con esos requisitos. ¿Puedes confirmar el nombre y el número?"
            if es else
            "I couldn’t find an exact match for those criteria. Can you confirm the name and number?"
        )
    else:
        text = (
            "No encontré ese nombre exacto en el catálogo. ¿Puedes confirmar cómo se escribe?"
            if es else
            "I couldn’t find that exact name in the catalog. Can you confirm the spelling?"
        )
    return text


def criterion_message(language: str, card, field: str) -> str:
    es = language == "es"
    if field == "exclusions":
        text = (
            f"Descarté {card.name} porque su ficha incluye algo que quieres evitar."
            if es else
            f"I excluded {card.name} because its entry lists something you want to avoid."
        )
    elif field == "flavors":
        labels = [getattr(f, "name_es" if es else "name_en", None) or f.name for f in card.flavors]
        flavors = ", ".join(labels)
        text = (
            f"La ficha de {card.name} no confirma ese sabor." if es else
            f"The catalog entry for {card.name} doesn't confirm that flavor."
        )
        if flavors:
            text += f" Los sabores indicados son {flavors}." if es else f" Listed flavors include {flavors}."
    else:
        labels = {
            "category": ("the requested category", "la categoría solicitada"),
            "thc": ("the requested THC level", "el nivel de THC solicitado"),
            "cbd": ("the requested CBD level", "el nivel de CBD solicitado"),
            "feelings": ("the requested effects", "los efectos solicitados"),
            "terpenes": ("the requested terpenes", "los terpenos solicitados"),
            "helps_with": ("that reported use", "ese uso"),
        }
        en_term, es_term = labels[field]
        text = (f"La ficha de {card.name} no confirma {es_term}." if es else
                f"The catalog entry for {card.name} doesn't confirm {en_term}.")
    return text
