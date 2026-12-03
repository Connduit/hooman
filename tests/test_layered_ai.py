import unittest

from neuromorphic_ai.layered_memory import (
    AdaptiveMemory,
    Document,
    EpisodicMemory,
    ExternalMemory,
    LayeredMemory,
    StableKnowledge,
)
from neuromorphic_ai.spiking_language import CharacterVocabulary, SpikingLanguageModel


class LayeredMemoryTests(unittest.TestCase):
    def test_retrieval_uses_all_memory_layers(self) -> None:
        memory = LayeredMemory(
            stable=StableKnowledge({"walking": "is a foundational motor skill"}),
            adaptive=AdaptiveMemory(),
            episodic=EpisodicMemory(),
            external=ExternalMemory([Document("manual", "motor vibration warning")]),
        )
        memory.adaptive.learn("motor status", "motor 3 is healthy", confidence=0.9)
        memory.remember("motor 3 produced a vibration warning", importance=0.9)

        sources = {result.source for result in memory.retrieve("motor vibration")}
        self.assertEqual(sources, {"stable", "adaptive", "episodic", "external"})

    def test_important_episode_can_be_consolidated(self) -> None:
        memory = LayeredMemory()
        memory.remember("user prefers metric units", importance=0.95)

        self.assertEqual(memory.consolidate(), 1)
        results = memory.retrieve("metric units")
        self.assertTrue(any(result.source == "adaptive" for result in results))


class SpikingLanguageTests(unittest.TestCase):
    def test_character_model_generates_known_vocabulary(self) -> None:
        corpus = "the motor is hot. the motor is safe. "
        vocabulary = CharacterVocabulary(corpus)
        model = SpikingLanguageModel(vocabulary, hidden_size=16, seed=3)
        model.train_text(corpus, epochs=2)

        generated = model.generate("the ", length=12)
        self.assertTrue(set(generated).issubset(set(corpus)))
        self.assertTrue(generated.startswith("the "))


if __name__ == "__main__":
    unittest.main()
