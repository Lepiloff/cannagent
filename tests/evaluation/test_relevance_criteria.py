from types import SimpleNamespace

import pytest

from app.core.smart_rag_service import SmartRAGService, _requests_combination
from .check_relevance import evaluate, load_cases, summarize, unmet


def test_criteria_cover_reference_and_separate_bilingual_cases():
    cases = load_cases()
    assert len({c["id"] for c in cases}) == len(cases) == 24
    assert sum("expected_top3_names" in c for c in cases) == 12
    assert {c["language"] for c in cases} == {"en", "es"}
    for case in cases:
        assert case["criteria"]
        unmet({}, case["criteria"])  # reject unsupported criteria


def test_criteria_are_independent_of_old_names_and_check_every_exclusion():
    case = next(c for c in load_cases() if c["id"] == "negation_relaxing_not_sleepy")
    cards = [dict(id=i, name=f"New {i}", feelings=[{"name": "Relaxed"}], negatives=[]) for i in range(5)]
    cards[-1].update(name="Dosidos", feelings=[{"name": "Relaxed"}, {"name": "Sleepy"}])
    response = {"response": "ok", "language": "en", "recommended_strains": cards}
    result = evaluate(case, response)
    assert result["matched_top3"] == 3 and result["violations"] == 1
    assert result["unmet"][-1] == ["avoid_effects"]
    assert evaluate(case, {**response, "recommended_strains": cards[:1]})["matched_top3"] == 1
    assert evaluate(case, {**response, "recommended_strains": [cards[0]] * 3})["error"] == "invalid_card_ids"
    failed = evaluate(case, {**response, "warnings": ["output_rejected"]})
    assert failed["matched_top3"] == 0
    assert summarize([result, failed]) == {"attempts": 2, "errors": 1, "matched_top3": 3,
                                           "slots": 6, "violations": 2}


def test_unmet_checks_translations_alternatives_and_unknowns():
    card = dict(category="Sativa", thc=None, cbd=0, feelings=["Enfoque", "Creativo"],
                negatives=["Mareado"], flavors=["Limón", "Piña"])
    assert not unmet(card, {"category": "Sativa", "feelings": ["Focused", "Creative"],
                            "any_flavors": ["lemon", "pine"], "max_cbd": 0})
    assert unmet(card, {"flavors": ["lemon", "pine"], "max_thc": 10, "avoid_effects": ["Dizzy"]}) == [
        "flavors", "max_thc", "avoid_effects"
    ]
    assert unmet({}, {"avoid_effects": ["Anxious"]}) == ["missing_avoid_effects"]
    with pytest.raises(ValueError):
        unmet(card, {"flavros": ["pine"]})


@pytest.mark.parametrize("query,expected", [
    ("happy and relaxed", True), ("creativa y enérgica", True),
    ("focus and creativity without anxiety or dizziness", True),
    ("limón y pino sin mareos ni paranoia", True),
    ("relaxing, no anxiety and no dry mouth", False),
    ("relaxed or happy", False), ("frutal o dulce y con poco THC", False),
    ("either focused or happy and not anxious", False), ("alegre/relajante", False),
])
def test_prefer_combinations_only_when_explicit(query, expected):
    assert _requests_combination(query) is expected


def test_veto_checks_both_tag_relations_but_does_not_exclude_helps_with():
    tag = SimpleNamespace(name="Dizzy", name_en="Dizzy", name_es="Mareado")
    card = SimpleNamespace(feelings=[], negatives=[tag], helps_with=[SimpleNamespace(name="Anxiety")])
    assert SmartRAGService._violates_excludes(card, ["Dizzy"], [])
    assert not SmartRAGService._violates_excludes(card, [], [], ["anxiety"])
    card.feelings, card.negatives = [tag], []
    assert SmartRAGService._violates_excludes(card, [], [], ["mareos"])
