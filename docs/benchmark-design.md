# Benchmark design proposal

## How this changes the existing plan

The [initial brief](project-brief.md) makes an SNN the default architecture.
The [research specification](research-spec.md) treats it as one candidate
alongside conventional learned models. Keep the existing spiking scripts as
reference experiments. Their isolated events and fixed timing task are useful
for checking behavior. A learned readout on those pairs gives limited evidence
about learning a new task or operating efficiently on a continuous stream.

## Proposed interfaces

| Component | Responsibility |
| --- | --- |
| Dataset and task | Produce timestamped inputs, target intervals, decision deadlines, and frozen train, validation, and test splits. Label overlaps and dropped inputs explicitly. |
| Model and learner | Consume the shared input records, emit timestamped predictions, and optionally fit from training examples. Expose state reset and declare what information is available during fitting and inference. |
| Scheduler | Provide fixed ticks or input-event delivery under a common simulated clock. Preserve event ordering and decision deadlines. |
| Evaluator | Match predictions to targets once, compute quality and latency metrics, and collect work counters through a shared interface. |
| Run record | Store the commit, seed, dataset version, model configuration, tuning budget, hardware and software details, and raw measurements. |

## First comparisons

1. **Isolate scheduling.** Run the same timestamp rule on fixed ticks and on
   input arrival. Match event timestamps and decision opportunities. Verify
   prediction parity before comparing work per simulated second across input
   rates. Report initialization, idle work, and event processing.
2. **Establish learned baselines.** Add a conventional classifier using
   causal timing features and a small recurrent model. Compare them with the
   spiking readout using the same events, label budget, tuning budget, and
   response deadline. Extend the task with jitter, distractors, and unseen
   channel combinations if the clean rule leaves no useful headroom.
3. **Choose a follow-up from measured failures.** Use error breakdowns to
   decide whether to test sparse routing, persistent memory, or adaptation.

Use held-out streams with independently generated examples. Define matching
tolerances, throughput conditions, and acceptable quality before tuning.
Report missed targets, false alarms per hour, and delay distributions. Record
operation counts and state accesses as software measurements. Bandwidth and
energy require named hardware, appropriate counters or instrumentation, and
measurement boundaries that include idle and input processing. Repeat noisy
measurements and report variation. Compare cost at matched capability and
capability at matched budget, preserving trade-offs when there is no clear
winner. Start on CPU and keep larger experiments feasible on a single RTX 4090.
