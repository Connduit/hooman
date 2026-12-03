import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from neuromorphic_ai.concept_language import LanguageExample
from neuromorphic_ai.developmental import (
    CheckpointManager,
    STAGES,
    load_checkpoint,
    make_new_model,
    save_checkpoint,
)
from neuromorphic_ai.layered_memory import LayeredMemory


class DevelopmentalCheckpointTests(unittest.TestCase):
    def test_stage_configs_have_increasing_capacity(self) -> None:
        self.assertLess(STAGES["baby"].replay_capacity, STAGES["adult"].replay_capacity)
        self.assertLess(STAGES["baby"].epochs, STAGES["adult"].epochs)

    def test_checkpoint_round_trip_preserves_model_and_memory(self) -> None:
        corpus = "the motor is hot . the pump is safe . " * 3
        model = make_new_model(corpus, hidden_size=12, config=STAGES["baby"])
        model.learn(
            [LanguageExample("the motor is", "hot", "state")],
            epochs=1,
        )
        memory = LayeredMemory()
        memory.stable.add("safety", "stop before maintenance")
        memory.remember("motor inspection completed", importance=0.9)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "baby.json"
            save_checkpoint(path, model, memory, stage="baby")
            restored, restored_memory, metadata = load_checkpoint(path)

        self.assertEqual(metadata["stage"], "baby")
        self.assertEqual(restored.vocabulary.tokens, model.vocabulary.tokens)
        self.assertEqual(
            restored.predict_next_token("the motor is"),
            model.predict_next_token("the motor is"),
        )
        self.assertEqual(len(restored_memory.episodic), 1)
        self.assertIn("safety", restored_memory.stable._facts)

    def test_checkpoint_manager_inspects_metadata(self) -> None:
        corpus = "the motor is hot . " * 3
        model = make_new_model(corpus, hidden_size=8, config=STAGES["baby"])
        memory = LayeredMemory()

        with TemporaryDirectory() as directory:
            manager = CheckpointManager(directory)
            path = manager.save(
                "baby",
                model,
                memory,
                stage="baby",
                training_step=12,
                metadata={"dataset": "starter"},
            )
            details = manager.inspect("baby")
            loaded, _, _ = manager.load("baby")

        self.assertEqual(path.name, "baby.json")
        self.assertEqual(details["metadata"]["training_step"], 12)
        self.assertEqual(details["metadata"]["dataset"], "starter")
        self.assertEqual(loaded.vocabulary.tokens, model.vocabulary.tokens)


if __name__ == "__main__":
    unittest.main()
