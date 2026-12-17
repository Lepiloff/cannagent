"""Compare both rankers in the same read-only PostgreSQL snapshot.

Use an isolated catalog, not the live service. No LLM or cache calls.
Run with EVAL_CATALOG_DATABASE_URL set and python -m tests.evaluation.compare_sql,
or python tests/evaluation/compare_sql.py from the project root.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.vector_search_service import VectorSearchService
from app.models.database import Strain


def _fingerprint(cards):
    # Taxonomy relations are unordered. Compare their complete bilingual data.
    data = []
    for card in cards:
        row = {field: getattr(card, field)
               for field in ("id", "name", "category", "slug", "thc", "cbd", "cbg")}
        for attr in ("feelings", "flavors", "negatives", "helps_with", "terpenes"):
            row[attr] = sorted(
                (tag.id, tag.name, getattr(tag, "name_en", None), getattr(tag, "name_es", None))
                for tag in getattr(card, attr)
            )
        data.append(row)
    return hashlib.sha256(json.dumps(data, default=str).encode()).hexdigest()


def _measure(conn, vector, language, selection, fast):
    # A separate ORM identity map per measurement prevents one side from
    # inheriting materialized rows from the other.
    with Session(bind=conn) as db:
        service = VectorSearchService(None, db)
        start = time.perf_counter()
        query = db.query(Strain).filter(Strain.active.is_(True))
        if selection == "thc":
            query = query.filter(Strain.thc >= 20)
        elif selection == "category":
            query = query.filter(Strain.category == "Indica")
        candidates = query.with_entities(Strain.id) if fast else query.all()
        cards = service._search_with_embedding(vector, candidates, language, 5)
        return {
            "ids": [s.id for s in cards],
            "digest": _fingerprint(cards),
            "ms": round((time.perf_counter() - start) * 1000, 2),
        }


def compare(conn, count):
    conn.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"))
    with Session(bind=conn) as db:
        total = db.query(Strain.id).filter(Strain.active.is_(True)).count()
        if total < 5:
            raise ValueError("An isolated catalog with at least five active rows is required")
    rows = []
    for i in range(count):
        language = "es" if i % 2 else "en"
        field = Strain.embedding_es if language == "es" else Strain.embedding_en
        with Session(bind=conn) as db:
            pool = db.query(field).filter(Strain.active.is_(True), field.isnot(None))
            vector_count = pool.count()
            if not vector_count:
                raise ValueError(f"No {language} vectors in the catalog")
            offset = (i * vector_count) // count
            vector = pool.order_by(Strain.id).offset(offset).limit(1).one()[0].tolist()
        selection = "all" if i < count // 2 else ("category" if i % 4 >= 2 else "thc")
        row = {"language": language, "filter": selection, "offset": offset}
        for key in (("fast", "legacy") if i % 4 in (0, 3) else ("legacy", "fast")):
            row[key] = _measure(conn, vector, language, selection, key == "fast")
        row["match"] = row["fast"]["digest"] == row["legacy"]["digest"]
        rows.append(row)
    summary = {"catalog_rows": total, "pairs": count, "matches": sum(r["match"] for r in rows)}
    for key in ("legacy", "fast"):
        times = [r[key]["ms"] for r in rows]
        summary[key] = {
            "p50_ms": round(statistics.median(times), 2),
            "p95_ms": round(statistics.quantiles(times, n=20, method="inclusive")[-1], 2),
        }
    return {"summary": summary, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=14)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    url = os.getenv("EVAL_CATALOG_DATABASE_URL")
    if not url or args.pairs < 2:
        parser.error("Provide EVAL_CATALOG_DATABASE_URL and at least two pairs")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            report = compare(conn, args.pairs)
    finally:
        engine.dispose()
    print(json.dumps(report["summary"], indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    return int(report["summary"]["matches"] != args.pairs)


if __name__ == "__main__":
    sys.exit(main())
