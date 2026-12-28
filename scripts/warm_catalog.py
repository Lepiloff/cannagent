"""Read the active catalog vectors once after deployment, outside API startup.

Run with python -m scripts.warm_catalog. No provider, session or Redis access.
"""
import json
import os
import sys
import time

from sqlalchemy import text


def warm_catalog(engine):
    with engine.begin() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        conn.execute(text("SET LOCAL lock_timeout = '250ms'"))
        conn.execute(text("SET LOCAL statement_timeout = '8s'"))
        conn.execute(text("SET LOCAL max_parallel_workers_per_gather = 0"))
        # Counting non-null columns alone won't fetch out-of-line (TOAST)
        # values. Compute the norms in PostgreSQL and return just two counts.
        # Cap the scan even if the catalog grows substantially.
        row = conn.execute(text("""
            SELECT count(vector_norm(embedding_es)) AS es,
                   count(vector_norm(embedding_en)) AS en
            FROM (
                SELECT embedding_es, embedding_en
                FROM strains_strain WHERE active IS TRUE LIMIT 6000
            ) AS active
        """)).mappings().one()
        return dict(row)


def main():
    if os.getenv("WARM_CATALOG_VECTORS", "true").lower() not in {"1", "true", "yes", "on"}:
        print("Catalog vector warmup disabled")
        return 0
    start = time.monotonic()
    try:
        from app.db.database import engine

        report = {"status": "ok", **warm_catalog(engine)}
    except Exception as exc:
        report = {"status": "failed", "error": type(exc).__name__}
    report["duration_ms"] = round((time.monotonic() - start) * 1000)
    print(json.dumps(report), flush=True)
    return int(report["status"] != "ok")


if __name__ == "__main__":
    sys.exit(main())
