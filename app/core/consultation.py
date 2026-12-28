"""Grounded answers and exact follow-up actions for the current recommendation."""
import re
from typing import Optional

from app.core.streamlined_analyzer import FollowUpIntent, QueryAnalysis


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
