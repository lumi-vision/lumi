import json
import sqlite3
import threading
from pathlib import Path
from datetime import datetime, timezone


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.RLock()
        self.conn.execute("CREATE TABLE IF NOT EXISTS items (collection TEXT, id TEXT, body TEXT, PRIMARY KEY(collection,id))")
        self.conn.commit()

    def put(self, collection, item):
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO items VALUES (?,?,?)", (collection, item["id"], json.dumps(item, ensure_ascii=False)))
            self.conn.commit()
        return item

    def get(self, collection, item_id):
        with self.lock:
            row = self.conn.execute("SELECT body FROM items WHERE collection=? AND id=?", (collection, item_id)).fetchone()
        return json.loads(row[0]) if row else None

    def all(self, collection):
        with self.lock:
            rows = self.conn.execute("SELECT body FROM items WHERE collection=? ORDER BY rowid DESC", (collection,)).fetchall()
        return [json.loads(row[0]) for row in rows]

    def patch(self, collection, item_id, *, preserve_order=False, **values):
        with self.lock:
            item = self.get(collection, item_id)
            if item is None:
                return None
            item.update(values)
            if preserve_order:
                with self.conn:
                    self.conn.execute(
                        "UPDATE items SET body=? WHERE collection=? AND id=?",
                        (json.dumps(item, ensure_ascii=False), collection, item_id),
                    )
                return item
            return self.put(collection, item)

    def remove_video(self, video_id, job_ids):
        with self.lock, self.conn:
            self.conn.executemany(
                "DELETE FROM items WHERE collection=? AND id=?",
                [("videos", video_id), *(("jobs", job_id) for job_id in job_ids)],
            )

    def close(self):
        self.conn.close()
