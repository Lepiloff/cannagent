"""
Deterministic Follow-up Executor

Handles follow-up queries using deterministic logic instead of LLM.
This eliminates hallucinations by guaranteeing that only session strains
are used in responses.

Architecture:
1. LLM extracts structured intent (what user wants to do)
2. This executor performs the operation deterministically on session strains
3. Template-based response generation (no LLM hallucination possible)
"""

import logging
from typing import List, Tuple, Optional, Literal
from pydantic import BaseModel, Field
from app.models.database import Strain

logger = logging.getLogger(__name__)


class FollowUpIntent(BaseModel):
    """
    Structured intent for follow-up queries.

    Extracted by LLM but executed deterministically.
    This separation ensures no hallucinations in the final response.
    """
    action: Literal["compare", "filter", "sort", "select", "describe"] = Field(
        ...,
        description="Action to perform on session strains"
    )
    field: Optional[str] = Field(
        None,
        description="Field to operate on: thc, cbd, category, effects, negatives"
    )
    order: Optional[Literal["asc", "desc"]] = Field(
        None,
        description="Sort order for compare/sort actions"
    )
    filter_value: Optional[str] = Field(
        None,
        description="Value to filter by (e.g., 'Indica', 'high')"
    )
    strain_indices: Optional[List[int]] = Field(
        None,
        description="Specific strain indices for select action (0-based)"
    )


class FollowUpExecutor:
    """
    Deterministic executor for follow-up queries.

    Key principle: LLM determines WHAT to do (intent),
    Python code determines HOW to do it (execution).

    This guarantees:
    - Only session strains are used
    - No hallucinated strain names
    - Correct mathematical comparisons
    - Predictable, testable results
    """

    def execute(
        self,
        intent: FollowUpIntent,
        session_strains: List[Strain],
        language: str = "en"
    ) -> Tuple[List[Strain], str]:
        """
        Execute follow-up intent deterministically.

        Args:
            intent: Structured intent from LLM
            session_strains: Strains from previous query
            language: Response language (en/es)

        Returns:
            Tuple[result_strains, response_text]
            Both are guaranteed to use only session strains
        """
        if not session_strains:
            return self._no_strains_response(language)

        logger.info(f"Executing follow-up: action={intent.action}, field={intent.field}, order={intent.order}")

        if intent.action in {"compare", "sort"}:
            return self._numeric(intent, session_strains, language)
        elif intent.action == "filter":
            return self._filter(intent, session_strains, language)
        elif intent.action == "select":
            return self._select(intent, session_strains, language)
        else:  # describe
            return self._describe(session_strains, language)

    def _numeric(self, intent, strains, language):
        """Compare only recorded percentages, retaining exact values and all ties."""
        field = intent.field
        if field not in {"thc", "cbd", "cbg"}:
            return self._describe(strains, language)
        es = language == "es"
        label = field.upper()
        descending = intent.order != "asc"
        known = [s for s in strains if getattr(s, field) is not None]
        if not known:
            return [], f"No hay datos de {label}." if es else f"No {label} data available."

        def value(card):
            return getattr(card, field)

        known.sort(key=value, reverse=descending)
        if intent.action == "sort":
            details = ", ".join(f"{s.name} ({value(s)}%)" for s in known)
            if es:
                order = "mayor a menor" if descending else "menor a mayor"
                text = f"Por {label}, de {order} — {details}."
            else:
                order = "highest to lowest" if descending else "lowest to highest"
                text = f"By {label}, {order} — {details}."
        else:
            best = value(known[0])
            winners = [s.name for s in known if value(s) == best]
            names = ", ".join(winners)
            if es:
                word = "más alto" if descending else "más bajo"
                text = f"El valor de {label} {word} registrado es del {best}% en {names}."
            else:
                word = "highest" if descending else "lowest"
                text = f"The {word} recorded {label} is {best}% for {names}."
            if len(winners) == 1 and len(known) > 1:
                second = known[1]
                text += (f" Le sigue {second.name} con {value(second)}%." if es else
                         f" {second.name} follows at {value(second)}%.")
        if len(known) < len(strains):
            text += (f" Omití las fichas sin datos de {label}." if es else
                     f" I skipped entries with no {label} data.")
        return known, text

    def _filter(
        self,
        intent: FollowUpIntent,
        strains: List[Strain],
        language: str
    ) -> Tuple[List[Strain], str]:
        """
        Filter strains by category or attribute.

        Handles: "show only indica", "just the hybrids", "filter by sativa"
        """
        field = intent.field or "category"
        filter_value = intent.filter_value

        if not filter_value:
            return strains, self._generate_list_response(strains, language)

        # Normalize filter value
        filter_value_lower = filter_value.lower()

        if field == "category":
            # Filter by category
            filtered = [
                s for s in strains
                if s.category and s.category.lower() == filter_value_lower
            ]
        else:
            # For other fields, return all (not implemented yet)
            filtered = strains

        if not filtered:
            if language == "es":
                response = f"No hay cepas {filter_value} en la lista anterior."
            else:
                response = f"There are no {filter_value} strains in the previous list."
            return [], response

        # Generate response
        names = ", ".join([s.name for s in filtered])
        if language == "es":
            if len(filtered) == 1:
                response = f"De la lista anterior, solo {names} es {filter_value}."
            else:
                response = f"De la lista anterior, las cepas {filter_value} son: {names}."
        else:
            if len(filtered) == 1:
                response = f"From the previous list, only {names} is a {filter_value}."
            else:
                response = f"From the previous list, the {filter_value} strains are: {names}."

        return filtered, response

    def _select(
        self,
        intent: FollowUpIntent,
        strains: List[Strain],
        language: str
    ) -> Tuple[List[Strain], str]:
        """
        Select specific strains by index or position.

        Handles: "the first one", "tell me about the second", "pick #3"
        """
        indices = intent.strain_indices or [0]

        # Validate indices
        valid_indices = [i for i in indices if 0 <= i < len(strains)]

        if not valid_indices:
            # Invalid selection, return all
            if language == "es":
                response = f"No encontré esa selección. Las opciones disponibles son: {', '.join([s.name for s in strains])}."
            else:
                response = f"I couldn't find that selection. Available options are: {', '.join([s.name for s in strains])}."
            return strains, response

        # Get selected strains
        selected = [strains[i] for i in valid_indices]

        # Generate response about selected strain(s)
        if len(selected) == 1:
            strain = selected[0]
            facts = [f"{getattr(strain, name)}% {name.upper()}"
                     for name in ("thc", "cbd") if getattr(strain, name) is not None]
            category = strain.category or ("desconocida" if language == "es" else "unknown")
            response = f"{strain.name} ({category})"
            if facts:
                response += " · " + ", ".join(facts)
            response += "."
        else:
            names = ", ".join([s.name for s in selected])
            if language == "es":
                response = f"Has seleccionado: {names}."
            else:
                response = f"You've selected: {names}."

        return selected, response

    def _describe(
        self,
        strains: List[Strain],
        language: str
    ) -> Tuple[List[Strain], str]:
        """
        Describe the current strain list.

        Handles: "tell me about them", "what are these?", "describe the options"
        """
        return strains, self._generate_list_response(strains, language)

    def _generate_list_response(
        self,
        strains: List[Strain],
        language: str
    ) -> str:
        """Generate a descriptive response for a list of strains."""
        if not strains:
            return self._no_strains_response(language)[1]

        # Build strain summaries
        summaries = []
        for s in strains[:5]:  # Limit to 5
            thc_str = f"{s.thc}% THC" if s.thc is not None else ""
            cbd_str = f"{s.cbd}% CBD" if s.cbd is not None else ""
            cannabinoids = ", ".join(filter(None, [thc_str, cbd_str]))
            summaries.append(f"{s.name} ({s.category or '?'}, {cannabinoids})")

        strain_list = "; ".join(summaries)

        if language == "es":
            response = f"Aquí tienes las opciones: {strain_list}."
        else:
            response = f"Here are your options: {strain_list}."

        return response

    def _no_strains_response(self, language: str) -> Tuple[List[Strain], str]:
        """Response when no session strains available."""
        if language == "es":
            response = "No hay cepas previas para comparar. ¿Te gustaría hacer una nueva búsqueda?"
        else:
            response = "There are no previous strains to compare. Would you like to start a new search?"

        return [], response


# Convenience function for intent detection keywords
def detect_follow_up_intent_keywords(query: str) -> Optional[FollowUpIntent]:
    """
    Rule-based fallback for follow-up intent detection.

    Used when LLM fails to extract intent or as validation.
    """
    query_lower = query.lower()

    # Compare patterns
    compare_highest = ["highest", "most", "strongest", "potent", "más alto", "más fuerte", "mayor"]
    compare_lowest = ["lowest", "least", "mildest", "weakest", "más bajo", "más suave", "menor"]

    # Field detection
    thc_keywords = ["thc", "potency", "potente", "fuerte", "strong"]
    cbd_keywords = ["cbd", "medical", "medicinal"]

    # Action detection
    if any(kw in query_lower for kw in compare_highest):
        field = "thc"
        if any(kw in query_lower for kw in cbd_keywords):
            field = "cbd"
        return FollowUpIntent(action="compare", field=field, order="desc")

    if any(kw in query_lower for kw in compare_lowest):
        field = "thc"
        if any(kw in query_lower for kw in cbd_keywords):
            field = "cbd"
        return FollowUpIntent(action="compare", field=field, order="asc")

    # Filter patterns
    filter_indica = ["indica", "only indica", "just indica", "solo indica"]
    filter_sativa = ["sativa", "only sativa", "just sativa", "solo sativa"]
    filter_hybrid = ["hybrid", "only hybrid", "just hybrid", "solo híbrido", "híbrido"]

    if any(kw in query_lower for kw in filter_indica):
        return FollowUpIntent(action="filter", field="category", filter_value="Indica")
    if any(kw in query_lower for kw in filter_sativa):
        return FollowUpIntent(action="filter", field="category", filter_value="Sativa")
    if any(kw in query_lower for kw in filter_hybrid):
        return FollowUpIntent(action="filter", field="category", filter_value="Hybrid")

    # Select patterns
    select_first = ["first one", "first", "primero", "primera", "#1"]
    select_second = ["second one", "second", "segundo", "segunda", "#2"]

    if any(kw in query_lower for kw in select_first):
        return FollowUpIntent(action="select", strain_indices=[0])
    if any(kw in query_lower for kw in select_second):
        return FollowUpIntent(action="select", strain_indices=[1])

    # Default to describe
    return FollowUpIntent(action="describe")
