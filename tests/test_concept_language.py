import unittest

from neuromorphic_ai.concept_language import (
    HierarchicalSpikingLanguageModel,
    HybridSubwordVocabulary,
    LanguageExample,
    StreamingHierarchicalSpikingLanguageModel,
    WordVocabulary,
)
from neuromorphic_ai.layered_memory import LayeredMemory, StableKnowledge


class HierarchicalLanguageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus = "the motor is hot . the pump is safe . stop the motor ."
        self.vocabulary = WordVocabulary(self.corpus)
        self.model = HierarchicalSpikingLanguageModel(
            self.vocabulary,
            ["equipment", "state", "action", "other"],
            hidden_size=24,
            seed=4,
        )

    def test_concept_and_token_heads_learn(self) -> None:
        examples = [
            LanguageExample("the", "motor", "equipment"),
            LanguageExample("the motor is", "hot", "state"),
            LanguageExample("the pump is", "safe", "state"),
            LanguageExample("stop the", "motor", "equipment"),
        ]
        self.model.learn(examples, epochs=8)

        self.assertEqual(self.model.predict_concept("the motor is"), "state")
        self.assertEqual(self.model.predict_next_token("the motor is"), "hot")

    def test_response_retrieves_layered_memory(self) -> None:
        self.model.learn(
            [LanguageExample("the motor is", "hot", "state")],
            epochs=5,
        )
        memory = LayeredMemory(
            stable=StableKnowledge({"safety": "stop the motor before maintenance"})
        )
        response = self.model.respond("motor safety", memory, length=2)

        self.assertEqual(response.concept, "state")
        self.assertTrue(response.memories)
        self.assertIn("stop", response.text)

    def test_held_out_metrics_report_oov_and_perplexity(self) -> None:
        self.model.learn_corpus(
            self.corpus,
            concept_for_token={
                "motor": "equipment",
                "pump": "equipment",
                "hot": "state",
                "safe": "state",
                "stop": "action",
            },
            epochs=2,
        )
        metrics = self.model.evaluate_text(
            "the unknown motor is hot .",
            concept_for_token={"motor": "equipment", "hot": "state"},
        )

        self.assertGreater(metrics["perplexity"], 0.0)
        self.assertGreater(metrics["oov_rate"], 0.0)
        self.assertGreaterEqual(metrics["top_k_accuracy"], metrics["token_accuracy"])

    def test_hybrid_tokenizer_decomposes_rare_words(self) -> None:
        vocabulary = HybridSubwordVocabulary("motor motor pump pump", min_word_frequency=2)
        tokens = vocabulary.tokenize("motor unknown")

        self.assertEqual(tokens[:1], ["motor"])
        self.assertEqual(tokens[1:], list("unknown"))

    def test_streaming_model_keeps_event_state_between_tokens(self) -> None:
        model = StreamingHierarchicalSpikingLanguageModel(
            self.vocabulary,
            ["equipment", "state", "action", "other"],
            hidden_size=12,
            seed=5,
        )
        for synapses in model.reservoir.input_synapses.connections.values():
            for synapse in synapses:
                synapse.weight = 1.0

        model.observe("the motor")
        first_state = model.working_memory.state[:]
        model.observe("is hot")
        second_state = model.working_memory.state[:]

        self.assertTrue(any(value > 0.0 for value in first_state))
        self.assertNotEqual(first_state, second_state)

    def test_language_replay_buffer_is_bounded(self) -> None:
        model = HierarchicalSpikingLanguageModel(
            self.vocabulary,
            ["equipment", "state", "action", "other"],
            hidden_size=12,
            seed=6,
            replay_capacity=2,
            replay_per_update=1,
        )
        examples = [
            LanguageExample("the", "motor", "equipment"),
            LanguageExample("the motor is", "hot", "state"),
            LanguageExample("the pump is", "safe", "state"),
        ]
        model.learn(examples, epochs=1)

        self.assertEqual(len(model.language_replay), 2)

    def test_incremental_training_uses_stream_state_and_replay(self) -> None:
        model = StreamingHierarchicalSpikingLanguageModel(
            self.vocabulary,
            ["equipment", "state", "action", "other"],
            hidden_size=12,
            seed=8,
            replay_capacity=8,
            replay_per_update=1,
        )
        completed = []
        model.learn_corpus_incremental(
            self.corpus,
            concept_for_token={"motor": "equipment", "hot": "state"},
            epochs=1,
            progress=lambda current, total: completed.append((current, total)),
        )

        self.assertEqual(completed[-1][0], completed[-1][1])
        self.assertLessEqual(len(model.replay), 8)
        self.assertTrue(model.working_memory.recall_recent())


if __name__ == "__main__":
    unittest.main()
