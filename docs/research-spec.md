# Hooman — Brain-Inspired AI Architecture Research

## Project Objective

Hooman is an experimental AI architecture research project focused on developing more efficient, adaptive, and generalizable artificial intelligence.

The objective is to achieve equal or greater AI capabilities while reducing:

- Computational requirements
- Memory consumption
- Memory bandwidth requirements
- Energy consumption
- Training data requirements
- Training and inference costs

The human brain should serve as a source of computational inspiration, not as a biological system that must be replicated exactly.

We are not attempting to simulate a human brain, develop an LLM wrapper, or artificially reproduce consciousness. We are investigating the computational principles that make biological intelligence effective and determining whether those principles can improve artificial intelligence.

## 1. Current AI Problems and Biological Solutions

### P1 — Computational Inefficiency

**Current AI problem:**
Dense neural networks execute largely fixed computational pathways, potentially performing unnecessary calculations regardless of task complexity.

**Biological mechanisms:**
- Sparse neural activation
- Selective attention
- Specialized neural populations
- Event-driven communication
- Excitatory and inhibitory connections
- Adaptive allocation of cognitive effort
- Recurrent neural processing

**Potential engineering solutions:**
- Sparse neural networks
- Conditional computation
- Mixture of experts
- Adaptive computational depth
- Event-driven computation
- Dynamic neural routing
- Recurrent architectures

**Objective:** Perform only the computation necessary to solve a given problem.

### P2 — Excessive Memory Requirements

**Current AI problem:**
Modern AI models require billions of parameters to represent acquired knowledge, resulting in substantial memory requirements.

**Biological mechanisms:**
- Sparse distributed representations
- Associative knowledge representation
- Hierarchical abstraction
- Reuse of neural representations
- Selective information retention
- Compositional knowledge representation

**Potential engineering solutions:**
- Sparse distributed representations
- Associative neural memory
- Hyperdimensional computing
- Vector symbolic architectures
- Parameter sharing
- Low-bit representations
- Hierarchical and compositional representations

**Objective:** Represent more knowledge using fewer computational and memory resources.

### P3 — Memory Bandwidth Bottleneck

**Current AI problem:**
Moving model weights and intermediate data between memory and processing units creates significant performance and energy bottlenecks.

**Biological mechanisms:**
- Information stored locally within synaptic connections
- Distributed computation
- Local dendritic processing
- Event-driven communication
- Parallel neural processing
- Localized synaptic modifications

**Potential engineering solutions:**
- Neuromorphic computing
- Compute-in-memory
- Distributed neural computation
- Local synaptic storage
- Hardware-aware network partitioning
- Sparse event routing
- Custom computational dataflows

**Objective:** Minimize unnecessary data movement and perform computation as close to stored information as possible.

### P4 — Inefficient Learning

**Current AI problem:**
Modern AI models often require enormous amounts of training data and computational resources to acquire useful capabilities.

**Biological mechanisms:**
- Associative learning
- Predictive learning
- Reinforcement learning
- Observational learning
- Experiential learning
- Transfer learning
- Active exploration
- Selective attention
- Learning from novelty and unexpected outcomes
- Innate structural biases

**Potential engineering solutions:**
- Predictive coding
- Self-supervised learning
- Hebbian learning
- Meta-learning
- Active learning
- Prioritized experience replay
- Curriculum learning
- Compositional learning
- Multiple complementary learning objectives
- Learned world models

**Objective:** Acquire reusable knowledge and capabilities using fewer training examples and computational operations.

### P5 — Continual Learning and Catastrophic Forgetting

**Current AI problem:**
Deployed models generally have fixed parameters. Updating these parameters with new knowledge can interfere with previously acquired capabilities.

**Biological mechanisms:**
- Synaptic plasticity
- Metaplasticity
- Homeostatic plasticity
- Complementary learning systems
- Fast episodic learning
- Slow knowledge consolidation
- Memory replay during sleep and wakefulness
- Context-dependent learning
- Regulation of synaptic strength

**Potential engineering solutions:**
- Fast and slow trainable weights
- Multiple learning timescales
- Experience replay
- Local learning rules
- Spike-timing-dependent plasticity (STDP)
- Reward-modulated plasticity
- Selective parameter updates
- Dynamic network connectivity
- Structural plasticity
- Memory consolidation
- Continual learning algorithms

**Objective:** Enable continuous learning while preserving previously acquired knowledge and maintaining network stability.

### P6 — Inefficient Memory Architecture

**Current AI problem:**
Knowledge stored in model parameters is difficult to selectively retrieve, update, organize, or remove. Context windows provide temporary memory but become increasingly expensive as they grow.

**Biological mechanisms:**
- Working memory
- Episodic memory
- Semantic memory
- Procedural memory
- Associative memory
- Content-addressable retrieval
- Pattern completion
- Pattern separation
- Selective forgetting
- Memory consolidation
- Hierarchical knowledge organization

**Potential engineering solutions:**
- Learnable associative memory
- Modern Hopfield networks
- Hyperdimensional computing
- Vector symbolic architectures
- Persistent recurrent state
- Differentiable memory
- Hierarchical memory
- Content-addressable retrieval
- Selective memory consolidation

**Objective:** Develop an intrinsic memory architecture that efficiently stores, retrieves, associates, updates, and consolidates information.

### P7 — Unreliable Reasoning and Hallucinations

**Current AI problem:**
Models can produce statistically plausible but factually incorrect outputs and fail to reason consistently.

**Biological mechanisms:**
- Metacognition
- Confidence estimation
- Error monitoring
- Sensory grounding
- Internal simulation
- External verification
- Inhibitory control
- Recurrent deliberation
- Adaptive cognitive effort

**Potential engineering solutions:**
- Calibrated uncertainty estimation
- Adaptive reasoning depth
- Recurrent reasoning
- Learned verification
- Predictive world models
- Internal search
- Constraint-based reasoning
- Neuro-symbolic reasoning
- Feedback-driven error correction

**Objective:** Improve reasoning reliability and reduce computational resources wasted on incorrect solutions.

### P8 — Limited Generalization

**Current AI problem:**
Models can struggle to apply acquired knowledge to unfamiliar situations or novel combinations of existing concepts.

**Biological mechanisms:**
- Compositional reasoning
- Analogical reasoning
- Hierarchical abstraction
- Causal reasoning
- Transfer learning
- Rule-based reasoning
- Similarity-based reasoning
- Mental simulation
- Active experimentation

**Potential engineering solutions:**
- Compositional neural architectures
- Hierarchical representation learning
- Relational representations
- Causal learning
- Meta-learning
- Neuro-symbolic architectures
- Predictive world models
- Concept-based learning
- Systematic generalization
- Active exploration

**Objective:** Enable the model to solve unfamiliar problems by recombining, adapting, and applying existing knowledge rather than requiring training on every possible scenario.

### P9 — Poor Interpretability

**Current AI problem:**
Distributed neural representations make it difficult to understand why a model produces particular outputs.

**Biological mechanisms:**
- Functional specialization
- Higher-level conceptual representations
- Metacognition
- Conscious reflection

The human brain has not fully solved interpretability. Human explanations are not necessarily faithful representations of underlying neural computation.

**Potential engineering solutions:**
- Modular architectures
- Interpretable intermediate representations
- Neural activation tracing
- Explicit relational representations
- Mechanistic interpretability
- Neuro-symbolic reasoning
- Computational instrumentation

**Objective:** Improve our ability to inspect, diagnose, understand, and optimize the architecture without requiring complete interpretability.

## 2. Core Computational Principles

The following principles should be investigated as potential foundations for Hooman.

| Principle | Description | Problems Addressed |
|---|---|---|
| Sparse computation | Activate only relevant computational pathways | P1, P3 |
| Adaptive computation | Allocate resources according to task complexity | P1, P7 |
| Distributed local computation | Process information close to its storage location | P1, P3 |
| Event-driven computation | Perform operations in response to meaningful state changes | P1, P3 |
| Neuroplasticity | Adapt neural parameters and connections through experience | P4, P5 |
| Associative representation | Represent and retrieve knowledge through relationships | P2, P6, P8 |
| Predictive learning | Learn by minimizing errors between predictions and observations | P4, P7, P8 |
| Hierarchical abstraction | Extract reusable concepts from lower-level observations | P2, P4, P8 |
| Compositionality | Combine existing concepts to represent or solve new problems | P2, P4, P8 |
| Memory consolidation | Integrate new knowledge while preserving previous knowledge | P4, P5, P6 |
| Recurrent processing | Maintain internal state and iteratively refine computation | P6, P7, P8 |
| Multiple learning timescales | Separate rapid knowledge acquisition from slower generalization | P4, P5, P6 |
| Homeostasis | Regulate neural activity and maintain network stability | P5 |
| Self-organization | Allow useful computational structures to develop through learning | P4, P5, P8 |
| Metacognition | Estimate uncertainty and evaluate computational outcomes | P7 |

## 3. Relevant Research Fields

Investigate the following fields without prematurely committing to any single approach:

- NeuroAI
- Neuromorphic computing
- Efficient deep learning
- Neural architecture research
- Computational neuroscience
- Information theory
- Continual learning
- Predictive coding
- Associative memory
- Hyperdimensional computing
- Vector symbolic architectures
- State-space models
- Recurrent neural networks
- Spiking neural networks
- Self-organizing neural networks
- Neuroevolution
- Neuro-symbolic AI
- Algorithm–hardware co-design
- Analog computing
- Photonic computing
- Compute-in-memory

Quantum computing is currently outside the scope of the project.

## 4. Fundamental Research Questions

- RQ-01: What is the most efficient way to represent knowledge?
- RQ-02: What is the most efficient way to process knowledge?
- RQ-03: What is the most efficient way to acquire knowledge?
- RQ-04: How can new knowledge be acquired without destroying previous knowledge?
- RQ-05: How can existing knowledge be combined to solve unfamiliar problems?
- RQ-06: How can computation be dynamically allocated based on task complexity?
- RQ-07: How can memory and computation be more tightly integrated?
- RQ-08: Which physical computing architecture best executes these mechanisms?

## 5. Architectural Design Philosophy

The [neuromorphic design direction](neuromorphic-design.md) records the
current implementation priority. Hooman explores biologically grounded model
mechanisms first and uses conventional approaches as experimental controls.
The choice among specific neuromorphic architectures remains open.

Hooman should remain architecture-independent during the initial research phase.

Do not assume that Transformers, spiking neural networks, state-space models, neuromorphic hardware, or any other existing architecture represents the optimal solution.

The project should follow these principles:

1. Intelligence should primarily emerge from learning rather than explicitly programmed behavior.
2. Biological mechanisms should be investigated for their computational benefits, not biological accuracy.
3. Conventional AI techniques should be retained wherever they outperform alternatives.
4. Architectural decisions must be supported by mathematical reasoning and reproducible experiments.
5. Individual mechanisms should be evaluated independently before combining them.
6. Efficiency improvements must be evaluated against model capability.
7. Hardware and software should eventually be optimized together.
8. The architecture should support research into continuous learning, persistent state, and adaptive computation.
9. The project should not depend on pretrained LLMs as its fundamental source of intelligence.
10. No mechanism should be considered successful merely because it resembles the human brain.

## 6. Evaluation Metrics

All proposed architectures should be evaluated using measurable criteria.

**Capability metrics:**
- Accuracy
- Reasoning reliability
- Generalization to unseen problems
- Knowledge retention
- Transfer learning performance
- Adaptation to new tasks

**Efficiency metrics:**
- Total parameter count
- Active parameter count
- Peak memory consumption
- Memory traffic
- Training FLOPs
- Inference FLOPs
- Training samples required
- Training duration
- Inference latency
- Throughput
- Energy per successful task

**Continual learning metrics:**
- Catastrophic forgetting
- Forward transfer
- Backward transfer
- Learning speed
- Long-term network stability
- Retention of plasticity

Compare architectures under equivalent resource budgets and equivalent capability targets. Use Pareto-front analysis to evaluate trade-offs between accuracy, computational cost, memory, energy, and learning efficiency.

## 7. Initial Project Direction

The initial goal is research and problem definition, not immediate implementation of a complete AI model.

Before choosing an architecture:

1. Establish conventional neural network baselines.
2. Investigate the root causes of P1–P9.
3. Review relevant biological mechanisms and computational implementations.
4. Identify established mechanisms versus experimental hypotheses.
5. Determine which mechanisms can be independently tested.
6. Develop reproducible benchmark environments.
7. Formulate measurable hypotheses.
8. Evaluate alternative architectures under controlled conditions.
9. Combine successful mechanisms into progressively more capable architectures.
10. Investigate specialized hardware only when justified by algorithmic requirements.

Initial experimentation should be feasible on a single NVIDIA RTX 4090 with 24 GB of VRAM.

Prefer small-scale, controlled experiments before attempting large-scale model training.

## 8. Instructions for Codex

Review the existing Hooman repository before making architectural decisions.

Use this document as the project's foundational research specification.

Initially:

- Document the project objectives, problems, computational principles, and research questions.
- Preserve existing repository work where appropriate.
- Identify any conflicts between the existing project architecture and this research direction.
- Maintain a research register containing candidate mechanisms, hypotheses, supporting literature, experimental results, and unresolved questions.
- Propose a modular experimental framework that permits fair comparisons between different architectures and learning algorithms.
- Distinguish experimentally validated claims from theoretical possibilities.
- Do not prematurely implement or commit to a final neural architecture.
- Do not assume that increasing model size constitutes an architectural improvement.
- Do not claim improvements without reproducible benchmark evidence.

The ultimate objective of Hooman is to discover more efficient ways of representing, acquiring, processing, and applying knowledge, using biological intelligence as inspiration while remaining open to superior mathematical and engineering alternatives.