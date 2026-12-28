"""Evaluation-only OpenAI response schema. No changes to the runtime analyzer."""
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.core.streamlined_analyzer import FollowUpIntent, QueryAnalysis


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


_Category = Literal["Indica", "Sativa", "Hybrid"]
_Level = Literal["low", "medium", "high"]


class _Limits(_Record):
    category: _Category | None
    thc: _Level | None
    cbd: _Level | None


class _Want(_Record):
    flavors: list[str] | None
    effects: list[str] | None
    helps: list[str] | None
    terpenes: list[str] | None


class _Avoid(_Record):
    negatives: list[str] | None
    feelings: list[str] | None
    flavors: list[str] | None


class _Follow(_Record):
    action: Literal["compare", "filter", "sort", "select", "describe"]
    field: Literal["thc", "cbd", "cbg", "category"] | None
    order: Literal["asc", "desc"] | None
    filter_value: _Category | None
    strain_indices: list[int] | None


class _Reply(_Record):
    text: str
    suggestions: list[str]


class CompactAnalysis(_Record):
    kind: Literal["search", "follow", "answer", "off"]
    names: list[str] | None
    focus: Literal["explain", "thc", "cbd", "cbg", "effects", "flavors", "negatives", "terpenes"] | None
    limits: _Limits | None
    want: _Want | None
    avoid: _Avoid | None
    follow: _Follow | None
    reply: _Reply | None
    lang: Literal["en", "es"]
    confidence: float

    def to_analysis(self) -> QueryAnalysis:
        search = self.kind in ("search", "follow")
        if search == (self.reply is not None):
            raise ValueError("Only non-search turns must include a reply")
        if self.follow is not None and self.kind != "follow":
            raise ValueError("Unexpected follow-up intent")
        return QueryAnalysis(
            is_search_query=search,
            is_off_topic=self.kind == "off",
            is_follow_up=self.kind == "follow",
            specific_strain_names=self.names,
            answer_focus=self.focus,
            detected_category=self.limits.category if self.limits else None,
            thc_level=self.limits.thc if self.limits else None,
            cbd_level=self.limits.cbd if self.limits else None,
            required_flavors=self.want.flavors if self.want else None,
            required_effects=self.want.effects if self.want else None,
            required_helps_with=self.want.helps if self.want else None,
            required_terpenes=self.want.terpenes if self.want else None,
            exclude_negatives=self.avoid.negatives if self.avoid else None,
            excluded_feelings=self.avoid.feelings if self.avoid else None,
            excluded_flavors=self.avoid.flavors if self.avoid else None,
            follow_up_intent=FollowUpIntent(**self.follow.model_dump()) if self.follow else None,
            natural_response=self.reply.text if self.reply else ".",
            suggested_follow_ups=self.reply.suggestions if self.reply else [],
            detected_language=self.lang,
            confidence=self.confidence,
        )


_FORMAT = """RESPONSE FORMAT (JSON only):
Use kind=search for a new search, follow for a search on previous results,
answer for an in-scope non-search and off for off-topic. Set lang to TARGET LANGUAGE.
Use null for each unused group or field. Never emit an object of nulls.
names = specific_strain_names, focus = answer_focus.
limits contains category, thc and cbd levels. want contains required flavors, effects,
helps (required_helps_with) and terpenes. avoid contains negatives (exclude_negatives),
feelings (excluded_feelings) and flavors (excluded_flavors).
follow = follow_up_intent only for kind=follow. For search and follow set reply=null.
For answer and off provide reply.text and reply.suggestions in the target language.
Set confidence from 0 to 1.

Examples (unused fields omitted here for brevity):
relaxing but not sleepy → {"kind":"search","want":{"effects":["relaxed"]},"avoid":{"feelings":["sleepy"]}}
para dormir con alto thc sin paranoia → {"kind":"search","limits":{"thc":"high"},"want":{"helps":["insomnia"]},"avoid":{"negatives":["paranoia"]}}
indica sin sabor a tierra → {"kind":"search","limits":{"category":"Indica"},"avoid":{"flavors":["earthy"]}}
compare Blue Dream and Sour Diesel → {"kind":"search","names":["Blue Dream","Sour Diesel"],"focus":"explain"}
which has higher THC among these → {"kind":"follow","follow":{"action":"compare","field":"thc","order":"desc"}}
¿Y los efectos secundarios de la segunda? → {"kind":"follow","focus":"negatives","follow":{"action":"select","strain_indices":[1]}}
"""


def compact_prompts(system: str, user: str) -> tuple[str, str]:
    """Keep the rendered OpenAI policy, taxonomy, extraction rules and user data."""
    rules, separator, _ = system.partition("RESPONSE FORMAT (JSON only):")
    if not separator:
        raise ValueError("Expected the rendered OpenAI analysis prompt")
    rules = rules.replace('return natural_response="." and suggested_follow_ups=[]', "set reply=null")
    rules = rules.replace("Return empty array [] if not mentioned", "Return null if not mentioned")
    return rules + _FORMAT, user


class CompactAnalysisProvider:
    """Direct evaluation adapter. Keep normalization in StreamlinedQueryAnalyzer."""

    def __init__(self, provider):
        self.provider = provider

    async def agenerate_structured_response(self, system, user, output_schema):
        if output_schema is not QueryAnalysis:
            raise ValueError("Compact mode only supports query analysis")
        result = await self.provider.agenerate_structured_response(*compact_prompts(system, user), CompactAnalysis)
        return result.to_analysis()
