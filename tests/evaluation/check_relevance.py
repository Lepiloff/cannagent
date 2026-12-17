"""Score requested properties in actual cards for EN/ES, independently of old names.

Run against a test API with python tests/evaluation/check_relevance.py --mode both.
This uses real requests. It never writes to the reference datasets.
"""
import argparse
import json
import time
from pathlib import Path

if __package__:
    from . import eval_analysis as api
else:
    import eval_analysis as api


# Independent oracle for the localized labels used by these scenarios.
_LABELS = {
    "relajación": "relaxed", "enérgico": "energetic", "creativo": "creative",
    "elevado": "uplifted", "feliz": "happy", "eufórico": "euphoric",
    "soñoliento": "sleepy", "enfoque": "focused", "insomnio": "insomnia",
    "dolor": "pain", "ansiedad": "anxiety", "ansioso": "anxious",
    "paranoico": "paranoid", "mareado": "dizzy", "boca seca": "dry mouth",
    "cítricos": "citrus", "limón": "lemon", "pino": "pine", "fresa": "strawberry",
    "uva": "grape", "terroso": "earthy", "arándanos": "blueberry",
}


def load_cases():
    directory = Path(__file__).parent
    original = json.loads((directory / "relevance_set.json").read_text())["cases"]
    spec = json.loads((directory / "relevance_criteria.json").read_text())
    if set(spec["reference"]) != {case["id"] for case in original}:
        raise ValueError("Reference queries and criteria must cover the same IDs")
    return [dict(case, criteria=spec["reference"][case["id"]]) for case in original] + spec["additional"]


def _labels(items):
    result = set()
    for item in items:
        name = (item["name"] if isinstance(item, dict) else item).strip().casefold()
        result.add(_LABELS.get(name, name))
    return result


def unmet(card, criteria):
    """Report each missing property. Count an unknown concentration as missing."""
    failures = []
    for key, value in criteria.items():
        if key == "category":
            if card.get(key) != value:
                failures.append(key)
        elif key in ("min_thc", "max_thc", "min_cbd", "max_cbd"):
            bound, field = key.split("_")
            actual = card.get(field)
            if actual is None or (float(actual) < value if bound == "min" else float(actual) > value):
                failures.append(key)
        elif key in ("avoid_flavors", "avoid_effects"):
            fields = ("flavors",) if key == "avoid_flavors" else ("feelings", "negatives")
            if any(not isinstance(card.get(field), list) for field in fields):
                failures.append("missing_" + key)
                continue
            tags = set().union(*(_labels(card[field]) for field in fields))
            if tags & _labels(value):
                failures.append(key)
        elif key in ("feelings", "flavors", "helps_with", "any_feelings", "any_flavors"):
            tags = _labels(card.get(key.removeprefix("any_")) or [])
            required = _labels(value)
            matches = bool(tags & required) if key.startswith("any_") else required <= tags
            if not matches:
                failures.append(key)
        else:
            raise ValueError(f"Unknown criterion {key}")
    return failures


def evaluate(case, response):
    error = api._response_error(response)
    cards = response.get("recommended_strains") or []
    ids = [card.get("id") for card in cards]
    if not error:
        if response.get("language") != case["language"]:
            error = "wrong_language"
        elif not ids:
            error = "no_cards"
        elif None in ids or len(ids) != len(set(ids)):
            error = "invalid_card_ids"
    failures = [unmet(card, case["criteria"]) for card in cards]
    return {
        "id": case["id"], "language": case["language"], "error": error, "ids": ids,
        "matched_top3": 0 if error else sum(not f for f in failures[:3]),
        "violations": sum(any(k.startswith(("avoid_", "missing_avoid_")) for k in f) for f in failures),
        "unmet": failures,
    }


def summarize(rows):
    return {
        "attempts": len(rows), "errors": sum(bool(r["error"]) for r in rows),
        "matched_top3": sum(r["matched_top3"] for r in rows), "slots": 3 * len(rows),
        "violations": sum(r["violations"] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=api.API_BASE_URL)
    parser.add_argument("--mode", choices=("blocking", "stream", "both"), default="blocking")
    parser.add_argument("--delay", type=float, default=4.0, help="Seconds between requests")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    api.API_ENDPOINT = args.base_url.rstrip("/") + "/api/v1/chat/ask/"
    modes = ["blocking", "stream"] if args.mode == "both" else [args.mode]
    rows = []
    differences = []
    for case in load_cases():
        for mode in modes:
            if rows and args.delay > 0:
                time.sleep(args.delay)
            response = api.send_query(case["query"], case["language"], stream=mode == "stream")
            row = evaluate(case, response)
            rows.append(dict(row, mode=mode))
            if row["error"] or row["violations"] or row["matched_top3"] != 3:
                print(mode, row)
        if len(modes) == 2 and rows[-1]["ids"] != rows[-2]["ids"]:
            differences.append(case["id"])
    summary = summarize(rows)
    print(summary, "Different card order or IDs", differences)
    if args.output:
        args.output.write_text(json.dumps(dict(summary=summary, cases=rows, differences=differences), indent=2))
    return int(bool(differences or summary["errors"] or summary["violations"]
                    or summary["matched_top3"] != summary["slots"]))


if __name__ == "__main__":
    raise SystemExit(main())
