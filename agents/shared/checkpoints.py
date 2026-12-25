from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


@contextmanager
def undo_on_error(graph: Any, thread_id: str) -> Iterator[None]:
    """If the block fails, the graph forgets what it stored since the start of the block.

    LangGraph saves the state after every node. Without this, a message whose reply failed stays
    in the memory of the agent, and sending it again doubles it.
    """
    config = {"configurable": {"thread_id": thread_id}}
    before = graph.get_state(config).config
    try:
        yield
    except BaseException:
        if "checkpoint_id" in before["configurable"]:
            graph.update_state(before, None, as_node="__copy__")
        else:
            graph.checkpointer.delete_thread(thread_id)
        raise
