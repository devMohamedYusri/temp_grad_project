import json
import sqlite3
import datetime
import logging
from typing import List, Optional, Dict, Any

from src.core.config import settings

logger = logging.getLogger("multi_search.core.database")


class DatabaseManager:
    def __init__(self):
        # Use the centralized, absolute path from settings
        self.db_path = str(settings.db_path)
        settings.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    input_image_path TEXT,
                    output_image_path TEXT,
                    refined_prompt TEXT,
                    negative_prompt TEXT,
                    error TEXT,
                    metadata TEXT
                )
            """)
            conn.commit()

    def create_task(
        self, task_id: str, task_type: str, status: str = "processing", **kwargs
    ):
        now = datetime.datetime.now().isoformat()
        metadata = json.dumps(kwargs.get("metadata", {}))
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO tasks (id, type, status, created_at, updated_at, input_image_path, refined_prompt, negative_prompt, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    task_id,
                    task_type,
                    status,
                    now,
                    now,
                    kwargs.get("input_image_path"),
                    kwargs.get("refined_prompt"),
                    kwargs.get("negative_prompt"),
                    metadata,
                ),
            )
            conn.commit()

    # Allowed column names — whitelist to prevent SQL injection
    _ALLOWED_UPDATE_COLUMNS = frozenset(
        {
            "status",
            "output_image_path",
            "refined_prompt",
            "negative_prompt",
            "error",
            "metadata",
            "updated_at",
        }
    )

    def update_task(self, task_id: str, **kwargs):
        now = datetime.datetime.now().isoformat()
        fields = ["updated_at = ?"]
        values = [now]

        for key, value in kwargs.items():
            if key not in self._ALLOWED_UPDATE_COLUMNS:
                logger.warning("Ignoring unknown update column: %s", key)
                continue
            if key == "metadata" and isinstance(value, dict):
                fields.append(f"{key} = ?")
                values.append(json.dumps(value))
            else:
                fields.append(f"{key} = ?")
                values.append(value)

        values.append(task_id)
        query = f"UPDATE tasks SET {', '.join(fields)} WHERE id = ?"

        with self._get_connection() as conn:
            conn.execute(query, tuple(values))
            conn.commit()

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,))
            row = cursor.fetchone()
            if row:
                task = dict(row)
                task["metadata"] = (
                    json.loads(task["metadata"]) if task["metadata"] else {}
                )
                return task
        return None

    def get_all_tasks(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)
            )
            rows = cursor.fetchall()
            tasks = []
            for row in rows:
                task = dict(row)
                task["metadata"] = (
                    json.loads(task["metadata"]) if task["metadata"] else {}
                )
                tasks.append(task)
            return tasks

    def fail_stuck_tasks(self):
        """Mark tasks that are stuck in 'processing' or 'queued' as 'failed'."""
        now = datetime.datetime.now().isoformat()
        with self._get_connection() as conn:
            conn.execute(
                """
                UPDATE tasks 
                SET status = 'failed', 
                    error = 'Task interrupted due to Studio auto-sleep',
                    updated_at = ?
                WHERE status IN ('processing', 'queued')
            """,
                (now,),
            )
            conn.commit()


db_manager = DatabaseManager()
