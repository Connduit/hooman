# Bottlenecks in current AI systems

Hooman is exploring which limits of current AI could motivate a neuromorphic
approach. The bottlenecks below span model behavior, training, and deployment.
Their importance depends on the task and where the system runs.

| Bottleneck | Where it shows up | What to measure |
| --- | --- | --- |
| Compute and memory traffic | Training large models requires substantial arithmetic and data movement. During autoregressive generation, reading weights and the attention cache can limit throughput, depending on batch size and context length. | Peak memory, bytes moved, throughput, latency, and total energy at a fixed quality target |
| Continuous sensing under a power budget | A model that processes every camera frame or sensor window can keep doing work during quiet periods. Sampling and batching can also add delay. | Idle and active power, energy per hour, time from event to decision, and missed detections |
| Temporal context and persistent memory | Long histories can be costly to store and search. A model can also struggle to retrieve the relevant event or preserve its order even when the history is available. | Accuracy versus delay and distractors, with memory use and retrieval latency |
| Adaptation after deployment | Changes in the environment can degrade performance. Updating a model with new examples can require compute or labels and can reduce performance on earlier conditions. | Examples, time, and energy needed to adapt, plus accuracy on both old and new conditions |
| Data efficiency and robustness | Performance can depend on coverage of rare cases and deployment conditions. Changes in noise, device, or environment can expose gaps in training data. | Learning curves versus labeled examples and error rates under defined shifts |
| Reliability of outputs | Generative models can produce confident factual errors. Classifiers can also be overconfident on unfamiliar inputs. The failure mode depends on what the system predicts. | Error rate, confidence calibration, and the fraction of inputs the system can handle at a chosen error rate |

## Where Hooman could investigate first

**Sparse, continuous inputs** are the clearest fit for an event-driven
experiment. If useful events arrive intermittently, a model that updates
in response to those events may do less work during quiet periods. Test
that hypothesis on a stream with quiet periods and bursts. Give a conventional
event-driven detector the same inputs so the comparison can distinguish the
benefit of event-driven execution from the effect of spiking computation.
Compare detection quality and response latency before interpreting cost.
In simulation, count operations and state updates. A hardware energy claim
requires measuring the target, including idle power and input processing.

**Online adaptation** is a second candidate if we want Hooman to keep
learning after deployment. Introduce a controlled change in the input and
measure how quickly the system recovers and how much previous performance
it retains. A conventional online learner provides a reference.

The proposed event-order task in the project brief tests whether a spiking
model can learn to use timing. To investigate a bottleneck, we would need to
add a constraint such as a tight response deadline, long idle periods, or a
distribution shift, then measure how the systems perform under that constraint.

## Starting references

- [FlashAttention](https://arxiv.org/abs/2205.14135) studies memory traffic in attention.
- [Lost in the Middle](https://arxiv.org/abs/2307.03172) examines retrieval across long input contexts.
- [Continual Learning of Deep Neural Networks, a survey](https://arxiv.org/abs/1802.07569) covers adaptation and forgetting.
- [Event-based Vision, a survey](https://arxiv.org/abs/1904.08405) describes event sensors and their tradeoffs.
- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) examines the relationship between confidence and accuracy.
