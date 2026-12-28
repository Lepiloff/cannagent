"""Grounded answers and exact follow-up actions for the current recommendation."""
import re
from typing import Optional

from app.core.streamlined_analyzer import FollowUpIntent, QueryAnalysis
from app.core.taxonomy_aliases import canonical_taxonomy_name


# Only these complete action labels can skip analysis, never fragments of a free-form question.
_ACTIONS = {
    "en": {
        "fit": "Which fits my preferences best and why?",
        "compare": "Compare effects",
        "thc": "Which has the lowest THC?",
        "effects": "What effects are reported?",
        "flavors": "What does it taste like?",
        "negatives": "What side effects are reported?",
        "terpenes": "Which terpenes are listed?",
    },
    "es": {
        "fit": "¿Cuál encaja mejor con mis preferencias y por qué?",
        "compare": "Comparar efectos",
        "thc": "¿Cuál tiene menos THC?",
        "effects": "¿Qué efectos se describen?",
        "flavors": "¿A qué sabe?",
        "negatives": "¿Qué efectos secundarios se describen?",
        "terpenes": "¿Qué terpenos aparecen en la ficha?",
    },
}

_TAGS = {
    "effects": ("feelings", "reported effects", "efectos descritos"),
    "flavors": ("flavors", "flavors", "sabores"),
    "negatives": ("negatives", "reported side effects", "efectos secundarios descritos"),
    "terpenes": ("terpenes", "terpenes", "terpenos"),
}


def localized_name(tag, language):
    if tag is None:
        return None
    if language == "es" and getattr(tag, "name_es", None):
        return tag.name_es
    return getattr(tag, "name_en", None) or getattr(tag, "name", None) or getattr(tag, "name_es", None)


def tag_names(tag):
    return {value.strip().casefold() for key in ("name", "name_en", "name_es")
            if (value := getattr(tag, key, None))}


# Spelling and translation variants only. A lemon note is a related flavor,
# never proof that the entry carries the broader citrus tag.
_FLAVOR_KEYS = {
    "cítrico": "citrus", "cítricos": "citrus", "cítrica": "citrus", "cítricas": "citrus",
    "citrico": "citrus", "citricos": "citrus", "citrica": "citrus", "citricas": "citrus",
    "limón": "lemon", "limon": "lemon", "lima": "lime", "naranja": "orange", "pomelo": "grapefruit",
    "mandarina": "tangerine", "pino": "pine",
}
_CITRUS_NOTES = {"lemon", "lime", "orange", "grapefruit", "tangerine", "mandarin"}


def flavor_key(term):
    term = term.strip().casefold()
    return _FLAVOR_KEYS.get(term, term)


def _flavor_list(labels, es):
    labels = [label.lower() for label in labels]
    if len(labels) == 1:
        return labels[0]
    return ", ".join(labels[:-1]) + (" y " if es else " and ") + labels[-1]


def omit_terpenes(query, analysis, preferences, cards):
    """Keep distinct terpene data available for explicit requests, including Spanish aliases."""
    preferences = preferences or {}
    if not analysis or not (analysis.excluded_flavors or preferences.get("excluded_flavors")):
        return False
    if (analysis.required_terpenes or preferences.get("required_terpenes")
            or analysis.answer_focus == "terpenes" or re.search(r"\bterpen\w*", query, re.I)):
        return False
    names = {t.name.casefold() for card in cards for t in card.terpenes}
    return not any(canonical_taxonomy_name("Terpene", word).casefold() in names
                   for word in re.findall(r"\w+", query))


def explain_matches(cards, language, flavors, effects):
    """Only explain positive traits verified on each card. Absence of a warning earns no credit."""
    es = language == "es"
    wanted_notes = {flavor_key(term) for term in flavors}
    wanted_effects = {term.strip().casefold() for term in effects}
    matches = []
    for card in cards:
        notes = [localized_name(t, language) for t in card.flavors
                 if any(flavor_key(n) in wanted_notes for n in tag_names(t))]
        feelings = [localized_name(t, language) for t in card.feelings if wanted_effects & tag_names(t)]
        if notes or feelings:
            matches.append((card.name.split(" | ")[0], sorted(notes), sorted(feelings)))
    if not matches:
        return ""

    def reason(notes, feelings):
        parts = []
        if notes:
            parts.append(("notas de " if es else "notes of ") + _flavor_list(notes, es))
        if feelings:
            labels = ", ".join(feelings)
            parts.append(f"«{labels}» entre los efectos descritos" if es else
                         f"“{labels}” among the reported effects")
        return (" y " if es else " and ").join(parts)

    if len(matches) == 2 and matches[0][1:] == matches[1][1:]:
        (a, notes, feelings), (b, _, _) = matches
        why = reason(notes, feelings)
        lines = [f"Compararía {a} y {b} porque ambas fichas indican {why}." if es else
                 f"I’d compare {a} and {b} because both entries list {why}."]
        # A recorded difference can help the user decide between equally good matches.
        for card, other in ((cards[0], cards[1]), (cards[1], cards[0])):
            shared = {localized_name(t, language) for t in other.flavors}
            extra = [note for t in card.flavors if (note := localized_name(t, language))
                     and note not in shared and note not in notes]
            if extra:
                name = card.name.split(" | ")[0]
                listed = _flavor_list(extra[:2], es)
                lines.append(f"La ficha de {name} también menciona {listed}." if es else
                             f"{name} also lists {listed}.")
    else:
        lines = [f"De lo que buscas, la ficha de {name} indica {reason(notes, feelings)}." if es else
                 f"Of the traits you asked for, {name} lists {reason(notes, feelings)}."
                 for name, notes, feelings in matches]
    return " ".join(lines)


def requests_citrus_note(query, analysis, intent):
    flavors = analysis.required_flavors or []
    if len(flavors) != 1 or flavor_key(flavors[0]) != "citrus":
        return False
    if re.search(r"\b(?:exact\w*|only|strictly|s[oó]lo|solamente|exclusivamente|[uú]nicamente)\b", query, re.I):
        return False
    if intent.action == "filter" and intent.filter_value:
        # A filter outside the verified criteria must not be silently discarded.
        if intent.field in ("flavor", "flavors"):
            return flavor_key(intent.filter_value) == "citrus"
        return (intent.field in (None, "category")
                and intent.filter_value.casefold() == (analysis.detected_category or "").casefold())
    return True


def related_citrus_note(cards, language):
    """Suggest a recorded note without promoting it to an exact catalog match."""
    es = language == "es"
    lines = []
    for card in cards:
        notes = [localized_name(t, language) for t in card.flavors
                 if any(flavor_key(n) in _CITRUS_NOTES for n in tag_names(t))]
        if notes:
            name = card.name.split(" | ")[0]
            others = [note for t in card.flavors if (note := localized_name(t, language)) and note not in notes]
            labels = _flavor_list(notes, es)
            line = f"La ficha de {name} indica notas de {labels}" if es else f"{name} lists notes of {labels}"
            if others:
                line += (", además de " if es else ", plus ") + _flavor_list(others, es)
            lines.append(line + ".")
    if not lines:
        return ""
    intro = ("No puedo confirmar la etiqueta exacta «cítricos». Estas son las notas afines de la lista."
             if es else "I can’t confirm an exact match for the citrus tag. Here are the related notes in your list.")
    return " ".join([intro, *lines])


def named_percentage(query):
    """Only a complete single-field question. The entire remainder must match an active name."""
    text = " ".join(query.strip(" ¿?!.").split())
    match = re.fullmatch(
        r"(?:(?:what is|what's) (?:the )?(thc|cbd|cbg)(?: content| percentage)? (?:of|in)|"
        r"cu[aá]nto (thc|cbd|cbg) tiene|cu[aá]l es el (?:porcentaje de )?(thc|cbd|cbg) de) (.+)",
        text, re.I,
    )
    if match:
        return match[4], (match[1] or match[2] or match[3]).lower()
    return None


def response_focus(query, analysis):
    """A topic label alone cannot answer a request for reasoning or a contrast."""
    focus = analysis.answer_focus
    intent = analysis.follow_up_intent
    if intent and intent.action in {"compare", "sort"}:
        if intent.field in {"thc", "cbd", "cbg"} and focus != "explain":
            return None
        # A list of tags cannot answer a relative question such as "which tastes strongest?".
        return "explain"
    if re.search(r"\b(?:why|differ(?:s|ences?)?|compare|por qu[eé]|diferencias?|compara(?:r)?)\b", query, re.I):
        return "explain"
    return focus


def _available_actions(cards, has_preferences):
    """Offer actions supported by the displayed cards in this session."""
    if len(cards) > 1:
        choices = ["fit"] if has_preferences else []
        if sum(bool(c.feelings) for c in cards) >= 2:
            choices.append("compare")
        if sum(c.thc is not None for c in cards) >= 2:
            choices.append("thc")
    else:
        choices = [key for key, (field, *_) in _TAGS.items() if getattr(cards[0], field)]
    return choices


def action_choices(cards, language, has_preferences):
    return [_ACTIONS[language][key] for key in _available_actions(cards, has_preferences)]


def action_analysis(query, cards, language, has_preferences) -> Optional[QueryAnalysis]:
    if not cards:
        return None
    text = query.casefold().strip(" ¿?!.")
    key = next((k for k, label in _ACTIONS[language].items() if label.casefold().strip(" ¿?!.") == text), None)
    if not key or key not in _available_actions(cards, has_preferences):
        return None
    intent = FollowUpIntent(action="describe")
    focus = key if key in _TAGS else "explain"
    if key == "thc":
        intent = FollowUpIntent(action="compare", field="thc", order="asc")
        focus = None
    return QueryAnalysis(
        natural_response=".", is_follow_up=True, detected_language=language, confidence=1,
        follow_up_intent=intent, answer_focus=focus,
    )


def answer_fact(card, focus, language):
    """One explicit question, one localized fact. Missing tags never imply absence."""
    es = language == "es"
    if focus in _TAGS:
        field, en_label, es_label = _TAGS[focus]
        label = es_label if es else en_label
        value = ", ".join(tag.name for tag in getattr(card, field))
    else:
        label = focus.upper()
        number = getattr(card, focus)
        value = f"{number}%" if number is not None else ""
    if not value:
        return (f"La ficha de {card.name} no incluye datos sobre {label}." if es else
                f"The catalog has no data on {label} for {card.name}.")
    if focus == "flavors":
        return (f"Las notas de sabor que puedo confirmar para {card.name} son {value}." if es else
                f"The flavor notes I can confirm for {card.name} are {value}.")
    if focus in _TAGS:
        return (f"La ficha de {card.name} incluye {value} entre los {label}." if es else
                f"The {label} listed for {card.name} include {value}.")
    return (f"La ficha de {card.name} indica un {value} de {label}." if es else
            f"The catalog lists {card.name} at {value} {label}.")


def answer_facts(cards, focus, language):
    text = "\n\n".join(answer_fact(card, focus, language) for card in cards)
    if focus in {"effects", "negatives"}:
        text += " La experiencia puede variar." if language == "es" else " Individual experiences can vary."
    return text


def profile(card, language):
    """Keep the first answer short and invite a specific follow-up."""
    es = language == "es"
    facts = [f"{key.upper()} {getattr(card, key)}%" for key in ("thc", "cbd", "cbg")
             if getattr(card, key) is not None]
    category = card.category
    if es:
        category = {"Indica": "índica", "Sativa": "sativa", "Hybrid": "híbrida"}.get(category, category)
    description = [part for part in (category, *facts) if part]
    intro = f"{card.name} ({', '.join(description)})." if description else f"{card.name}."
    lines = [intro]
    if card.feelings:
        effects = ", ".join(t.name for t in card.feelings[:3])
        lines.append(f"Los usuarios describen efectos como {effects}." if es else
                     f"Reported effects include {effects}.")
    if card.flavors:
        flavors = ", ".join(t.name for t in card.flavors[:3])
        lines.append(f"La ficha recoge notas de {flavors}." if es else
                     f"The flavor profile includes notes of {flavors}.")
    if card.negatives:
        negatives = ", ".join(t.name for t in card.negatives[:3])
        lines.append(f"También se han descrito efectos secundarios como {negatives}." if es else
                     f"Reported side effects include {negatives}.")
    if len(lines) == 1 and not description:
        lines.append("La ficha tiene pocos datos." if es else "The catalog has limited information.")
    lines.append("¿Qué te gustaría saber de esta variedad?" if es else
                 "What would you like to know about this strain?")
    return " ".join(lines)
