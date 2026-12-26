"""CLS-RSI §§3.1–3.3, Eqs. (1), (2), (4) and (6), and Appendix A, Table 6."""

import math
from dataclasses import asdict, dataclass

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
        # Eq. (6), z=1, rho=0.09. There is one source per run.
        return self.net >= -math.ceil(math.sqrt(0.09 * self.tasks))

    def record(self):
        """Eqs. (1)–(2). NFR uses all pairs, even when Wake credits only a subset."""
        return dict(
            **asdict(self),
            net=self.net,
            credited_net=self.gain,
            accuracy_delta=self.net / self.tasks,
            nfr=self.losses / self.tasks,
        )


def compare(before, after, touched=None):
    """A revision, removal or eviction can affect tasks that loaded the old skill."""
    if (
        not before
        or len(before.per_task) != len(before)
        or before.per_task.keys() != after.per_task.keys()
        or len(before) != len(after)
    ):
        raise ValueError("A paired gate requires identical task IDs")
    if any(score not in (0, 1) for run in (before, after) for score in run.per_task.values()):
        raise ValueError("CLS-RSI requires binary task scores")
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
    """Eq. (4) for Wake, Eq. (6) for Sleep, and §3.3's separate core gate."""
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
