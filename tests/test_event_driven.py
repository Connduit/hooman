import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from neuromorphic_ai.event_driven import (
    EventDrivenLIFReservoir,
    SpikeEvent,
    SparseSynapses,
    WorkingMemory,
    load_event_csv,
    stdp_delta,
)


class EventDrivenTests(unittest.TestCase):
    def test_sparse_synapses_only_propagate_connected_events(self) -> None:
        synapses = SparseSynapses()
        synapses.connect(2, 5, 0.75)

        self.assertEqual(synapses.propagate(2), [(5, 0.75)])
        self.assertEqual(synapses.propagate(1), [])

    def test_event_driven_reservoir_emits_spikes(self) -> None:
        reservoir = EventDrivenLIFReservoir(
            2,
            4,
            seed=2,
            connection_probability=1.0,
        )
        for synapse in reservoir.input_synapses.connections[0]:
            synapse.weight = 1.0
        events = [SpikeEvent(0.0, 0), SpikeEvent(1.0, 0)]

        output = reservoir.run(events)

        self.assertTrue(output)
        self.assertTrue(all(spike.time >= 0.0 for spike in output))

    def test_stdp_is_potentiating_when_precedes_post(self) -> None:
        self.assertGreater(stdp_delta(1.0, 2.0), 0.0)
        self.assertLess(stdp_delta(2.0, 1.0), 0.0)

    def test_working_memory_persists_and_decays_state(self) -> None:
        memory = WorkingMemory(2, decay=0.5)
        self.assertEqual(memory.update([1.0, 0.0]), [0.5, 0.0])
        self.assertEqual(memory.update([1.0, 0.0]), [0.75, 0.0])
        memory.clear()
        self.assertEqual(memory.state, [0.0, 0.0])

    def test_event_csv_loads_channels_and_labels(self) -> None:
        content = """timestamp,channel,magnitude,label
0.01,vibration_x,0.8,fault
0.02,temperature,0.4,fault
"""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "events.csv"
            path.write_text(content, encoding="utf-8")
            events, labels = load_event_csv(path)

        self.assertEqual(len(events), 2)
        self.assertEqual(labels, {"fault": 0})
        self.assertNotEqual(events[0].neuron, events[1].neuron)


if __name__ == "__main__":
    unittest.main()
