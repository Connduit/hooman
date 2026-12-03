"""Route learned word-to-block connections into the spiking selector."""

import re
from collections.abc import Callable, Iterable

from models.competition import Candidate, SearchResult
from models.spiking_competition import SpikeActivity, SpikingCompetition


class PromptedCompetition:
    """Use a written brief to excite program blocks before verification."""

    def __init__(self):
        self.weights: dict[tuple[str, str], float] = {}
        self.activity = SpikeActivity()

    @staticmethod
    def _words(text: str) -> set[str]:
        return set(re.findall(r"[a-z]+", text.casefold()))

    def teach(self, phrase: str, block: str, strength: float) -> None:
        """Pair the words of a short labeled phrase with a reusable block."""
        if not 0 < strength <= 1:
            raise ValueError("teaching strength must be in (0, 1]")
        for word in self._words(phrase):
            link = word, block
            current = self.weights.get(link, 0.0)
            self.weights[link] = current + strength * (1.0 - current)

    def search(
        self,
        prompt: str,
        candidates: Iterable[Candidate[str]],
        verify: Callable[[str], bool],
        *,
        budget: int,
        learn: bool = True,
    ) -> SearchResult[str]:
        words = self._words(prompt)
        active = sorted(link for link in self.weights if link[0] in words)
        routes = {f"link:{index}": link for index, link in enumerate(active)}
        race = SpikingCompetition({cue: self.weights[link] for cue, link in routes.items()})
        original = {candidate.value: candidate for candidate in candidates}
        routed = {
            source: Candidate(source, tuple(cue for cue, (_, block) in routes.items() if block in candidate.cues))
            for source, candidate in original.items()
        }

        def feedback(source: str) -> bool:
            accepted = verify(source)
            if learn:
                for cue in routed[source].cues:
                    link = routes[cue]
                    weight = self.weights[link]
                    target = 1.0 if accepted else 0.0
                    self.weights[link] = weight + 0.4 * (target - weight)
                    race.weights[cue] = self.weights[link]
            return accepted

        result = race.search(routed.values(), feedback, budget=budget)
        self.activity = race.activity
        choice = original[result.choice.value] if result.choice else None
        return SearchResult(choice, result.attempts)
