"""MCTS Node representation using __slots__."""

from __future__ import annotations

from typing import Any


class Node:
    """Single node in the MCTS search tree.

    Uses ``__slots__`` for compact per-node memory and explicit attribute layout.
    """

    __slots__ = (
        "node_id",
        "state",
        "action",
        "parent",
        "children",
        "visits",
        "total_value",
        "virtual_loss",
        "depth",
        "expanded",
        "terminal",
        "pruned",
    )

    def __init__(
        self,
        node_id: int,
        state: Any,
        *,
        action: str | None = None,
        parent: Node | None = None,
        depth: int = 0,
        terminal: bool = False,
    ) -> None:
        self.node_id: int = node_id
        self.state: Any = state
        self.action: str | None = action
        self.parent: Node | None = parent
        self.children: list[Node] = []
        self.visits: int = 0
        self.total_value: float = 0.0
        self.virtual_loss: int = 0
        self.depth: int = depth
        self.expanded: bool = False
        self.terminal: bool = terminal
        self.pruned: bool = False

    @property
    def n_eff(self) -> int:
        """Effective visit count including temporary virtual loss."""
        return self.visits + self.virtual_loss

    @property
    def mean_value(self) -> float:
        """Mean backpropagated value in [0, 1], or 0.0 if unvisited."""
        if self.visits == 0:
            return 0.0
        return self.total_value / self.visits

    def path_from_root(self) -> list[Node]:
        """Return the list of nodes from the root down to this node."""
        path: list[Node] = []
        cur: Node | None = self
        while cur is not None:
            path.append(cur)
            cur = cur.parent
        path.reverse()
        return path

    def __repr__(self) -> str:
        return (
            f"Node(id={self.node_id}, depth={self.depth}, action={self.action!r}, "
            f"visits={self.visits}, total_value={self.total_value:.3f}, "
            f"vl={self.virtual_loss}, pruned={self.pruned})"
        )
