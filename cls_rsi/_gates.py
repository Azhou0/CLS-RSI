"""Paired binary decisions for a single source benchmark."""

import math
from dataclasses import dataclass

from ._memory import loaded, tokens


@dataclass(frozen=True)
class Flips:
    wins: int
    losses: int
    credited_wins: int
    credited_losses: int
    tasks: int
    no_more_tokens: bool

    @property
    def net(self):
        return self.wins - self.losses

    @property
    def gain(self):
        return self.credited_wins - self.credited_losses

    @property
    def within_noise(self):
        return self.net >= -math.ceil(math.sqrt(0.09 * self.tasks))


def compare(before, after, touched=None):
    """A revision, removal or eviction can affect tasks that loaded the old skill."""
    if (
        not before
        or len(before.per_task) != len(before)
        or before.per_task.keys() != after.per_task.keys()
        or len(before) != len(after)
    ):
        raise ValueError("A paired gate requires identical task IDs")
    prior = {t.task.task_id: t for t in before}
    wins = losses = credited_wins = credited_losses = 0
    for t in after:
        key = t.task.task_id
        delta = after.per_task[key] - before.per_task[key]
        wins += delta > 0
        losses += delta < 0
        if touched is None or loaded(t, touched) or loaded(prior[key], touched):
            credited_wins += delta > 0
            credited_losses += delta < 0
    old, new = [tokens(t) for t in before], [tokens(t) for t in after]
    cheaper = None not in old + new and sum(new) <= sum(old)
    return Flips(wins, losses, credited_wins, credited_losses, len(after), cheaper)


def passes(phase, flips, *, adding=False):
    if phase == "wake":
        return flips.gain >= 1
    if phase == "repair":
        return flips.net >= 1
    if phase == "consolidate":
        return flips.within_noise and (flips.net >= 0 or flips.no_more_tokens)
    if phase in ("sleep", "audit"):
        return flips.within_noise and (
            flips.net >= int(adding) or (flips.net >= 0 and flips.no_more_tokens)
        )
    raise ValueError(f"Unknown phase {phase}")


def code_passes(phase, marginal):
    # Integer arithmetic keeps the 8 percentage point boundary exact.
    if phase == "wake":
        return 100 * marginal.net >= 8 * marginal.tasks
    return marginal.net >= 1
