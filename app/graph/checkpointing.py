
from contextlib import contextmanager

from langgraph.checkpoint.sqlite import SqliteSaver

from app.core.config import (
    CHECKPOINT_DIR,
    CHECKPOINT_DB
)


@contextmanager
def open_checkpointer():

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with SqliteSaver.from_conn_string(
        str(CHECKPOINT_DB)
    ) as checkpointer:

        yield checkpointer
