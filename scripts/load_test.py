from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.database import Database, utcnow


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=100_000)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        database = Database(Path(directory) / "load.sqlite3")
        now = utcnow()
        started = time.perf_counter()
        with database.connection() as conn:
            rows = []
            fts = []
            for index in range(args.records):
                sample_id = str(uuid.uuid4())
                bpm = random.choice(range(70, 181))
                key = random.choice(["C", "Cm", "D", "Dm", "E", "Em", "F", "Fm", "G", "Gm", "A", "Am"])
                name = f"pack_{index % 100}_kick_{bpm}_{key}_{index}"
                rows.append(
                    (
                        sample_id, f"load:{index}", name, ".wav", bpm, key,
                        "kick", "[]", "[]", "[]", now, now,
                    )
                )
                fts.append((sample_id, name, f"kick {bpm} {key}", "kick", f"pack {index % 100}"))
                if len(rows) == 1000:
                    conn.executemany(
                        """
                        INSERT INTO samples(
                          id,content_hash,name,extension,bpm,musical_key,sound_type,
                          instruments_json,genres_json,tags_json,created_at,updated_at
                        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                        """,
                        rows,
                    )
                    conn.executemany(
                        "INSERT INTO sample_search VALUES(?,?,?,?,?)", fts
                    )
                    rows.clear()
                    fts.clear()
            if rows:
                conn.executemany(
                    """
                    INSERT INTO samples(
                      id,content_hash,name,extension,bpm,musical_key,sound_type,
                      instruments_json,genres_json,tags_json,created_at,updated_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    rows,
                )
                conn.executemany("INSERT INTO sample_search VALUES(?,?,?,?,?)", fts)
        build_seconds = time.perf_counter() - started
        query_started = time.perf_counter()
        result = database.fetch_all(
            """
            SELECT sample_id FROM sample_search
            WHERE sample_search MATCH '"kick"* AND "128"*'
            ORDER BY bm25(sample_search,0,6,4,1.5,1) LIMIT 200
            """
        )
        query_ms = (time.perf_counter() - query_started) * 1000
        print(
            json.dumps(
                {
                    "records": args.records,
                    "build_seconds": round(build_seconds, 2),
                    "bm25_query_ms": round(query_ms, 2),
                    "results": len(result),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
