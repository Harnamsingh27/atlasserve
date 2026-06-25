from pathlib import Path

from atlasserve.db import connect, count_rows, init_db
from atlasserve.feedback import log_feedback


def test_feedback_logging_and_negative_queue(tmp_path: Path):
    db_path = tmp_path / "atlas.db"
    init_db(db_path)
    feedback_id = log_feedback("q", "a", [1, 2], -1, "wrong", db_path)

    with connect(db_path) as conn:
        assert feedback_id == 1
        assert count_rows(conn, "feedback") == 1
        assert count_rows(conn, "active_learning_queue") == 1
