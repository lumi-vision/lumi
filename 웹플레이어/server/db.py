import json
import sqlite3
import threading
from contextlib import closing, contextmanager
from pathlib import Path
from datetime import datetime, timezone


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.uri = path.resolve().as_uri()
        self.lock = threading.RLock()
        with self.connection(create=True) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS items (collection TEXT, id TEXT, body TEXT, PRIMARY KEY(collection,id))")

    @contextmanager
    def connection(self, *, create=False):
        # A removable drive can be reattached while the server is still running.
        mode = "rwc" if create else "rw"
        with self.lock, closing(sqlite3.connect(f"{self.uri}?mode={mode}", uri=True)) as conn, conn:
            yield conn

    def put(self, collection, item):
        with self.connection() as conn:
            conn.execute("INSERT OR REPLACE INTO items VALUES (?,?,?)", (collection, item["id"], json.dumps(item, ensure_ascii=False)))
        return item

    def get(self, collection, item_id):
        with self.connection() as conn:
            row = conn.execute("SELECT body FROM items WHERE collection=? AND id=?", (collection, item_id)).fetchone()
        return json.loads(row[0]) if row else None

    def all(self, collection):
        with self.connection() as conn:
            rows = conn.execute("SELECT body FROM items WHERE collection=? ORDER BY rowid DESC", (collection,)).fetchall()
        return [json.loads(row[0]) for row in rows]

    def patch(self, collection, item_id, *, preserve_order=False, **values):
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT body FROM items WHERE collection=? AND id=?", (collection, item_id)).fetchone()
            if row is None:
                return None
            item = json.loads(row[0])
            item.update(values)
            body = json.dumps(item, ensure_ascii=False)
            if preserve_order:
                conn.execute("UPDATE items SET body=? WHERE collection=? AND id=?", (body, collection, item_id))
            else:
                conn.execute("INSERT OR REPLACE INTO items VALUES (?,?,?)", (collection, item_id, body))
            return item

    def clear_job_history(self, video_id, job_ids):
        with self.connection() as conn:
            changed = conn.execute("""
                UPDATE items SET body = json_set(body, '$.history_hidden', json('true'))
                WHERE collection = 'jobs' AND id IN (SELECT value FROM json_each(?))
                  AND json_extract(body, '$.video_id') = ?
                  AND json_extract(body, '$.status') IN ('completed', 'failed', 'cancelled')
                  AND COALESCE(json_extract(body, '$.history_hidden'), 0) = 0
            """, (json.dumps(job_ids), video_id))
            return changed.rowcount

    def remove_videos(self, video_ids, job_ids):
        with self.connection() as conn:
            conn.executemany(
                "DELETE FROM items WHERE collection=? AND id=?",
                [*(("videos", key) for key in video_ids), *(("jobs", key) for key in job_ids)],
            )
