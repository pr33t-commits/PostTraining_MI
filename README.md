# Sequential Fine-Tuning, Forgetting & Circuit-Informed Retention

**Research status:** Project definition / experimental design. **Results:** Not yet reported.

> **Core question:** When a language model is fine-tuned sequentially on two tasks, can mechanistic interpretability help us understand—and potentially reduce—the loss of performance on the earlier task?

## Why this project?

Sequential fine-tuning is a common way to adapt an existing model, but improving performance on a new task can degrade behavior learned earlier. The practical challenge is to acquire **Task B** without unnecessarily sacrificing **Task A**.

This project investigates both the **behavioral phenomenon** (how much Task A performance changes) and a **mechanistic hypothesis** (whether identifying and intervening on task-relevant internal mechanisms can help). It also serves as a reproducible technical exploration of ideas and tools from two open-source repositories released by a startup whose research I am interested in.

The repositories are **reference implementations and sources of ideas**, not necessarily components of one unified framework. This project does not presume they must be integrated.

## Research questions

1. **Measure forgetting:** How does Task A performance change as Task B training progresses? Which training and task properties matter?
2. **Investigate mechanisms:** Can task-relevant features, components, or circuits be identified and causally tested? How do they change across checkpoints?
3. **Test retention interventions:** Can circuit-informed approaches improve Task A retention without unacceptable losses on Task B?
4. **Compare against practical baselines:** Do any mechanistic interventions outperform simpler approaches at comparable compute, data, and model-update budgets?

## Experimental setup

Let **A** be the original fine-tuning task and **B** the subsequent target task. Begin with the same base model and fixed evaluation protocols.

```mermaid
flowchart LR
    M[Base model] --> A[Fine-tune on Task A]
    A --> CA[Checkpoint after A]
    CA --> B[Fine-tune on Task B]
    B --> CB[Checkpoint after B]
    CA --> D[Task A mechanism analysis]
    D --> I[Circuit-informed intervention]
    I --> E[Alternative Task B fine-tuning / recovery]
    CB --> V[Evaluate A and B]
    E --> V
```

Evaluate Task A and Task B at the base checkpoint, after training on A, and throughout/after training on B. The primary measure of forgetting is the **change in Task A performance from immediately after A to after B**; it should not be confused with the change relative to the base model.

### Methods to compare

| Condition | Purpose |
|---|---|
| A → B sequential fine-tuning | Main forgetting baseline |
| Joint A+B fine-tuning or Task A replay during B (where feasible) | Stronger retention baseline; evaluates the effect of retaining Task A gradient signal |
| Regularization / parameter-preservation baseline (optional) | Tests a simpler non-mechanistic retention strategy |
| Circuit-informed protection, selective update, or recovery | Main research hypothesis; exact method to be chosen after validated circuit analysis |
| Random or matched-size intervention | Checks whether any benefit is specific to the discovered mechanism |

**Important:** A correlation, probe, or attribution map alone does not establish a causal circuit. The mechanistic work should incorporate activation patching, targeted ablation, or other appropriate causal interventions, with controls and validation splits.

### Metrics

- **Task A retention:** absolute and relative Task A score change from the checkpoint after A to later checkpoints; specify score direction (higher/lower is better).
- **Task B acquisition:** Task B performance improvement over the checkpoint after A.
- **Retention–plasticity trade-off:** Task A versus Task B performance across methods, checkpoints, and intervention strengths.
- **Mechanistic evidence:** effect sizes and specificity of targeted interventions relative to matched controls.
- **Costs:** data usage, training steps, wall-clock/GPU compute, and inference impact where material.

## Experiment design and validity

Initial work will prioritize **one small model, two well-defined tasks, a fixed evaluation harness, and a reproducible pilot**. Model, datasets, tasks, and precise methods are not finalized; they will be recorded before results are presented.

To make results credible:

- Separate train, development, and held-out test data; avoid leakage while finding circuits or selecting interventions.
- Keep evaluation prompts, tokenization, decoding settings, and scoring consistent across checkpoints.
- Preserve exact checkpoints, seeds, dependency versions, dataset revisions, and hyperparameters.
- Report repeated runs and variability where compute permits; disclose otherwise.
- Compare against interventions with equivalent parameter count, compute, or other relevant budgets where possible.
- Report failures, inconclusive findings, and threats to validity—not only successes.

## Visual research report

The project will favor an accessible, evidence-first presentation suitable for a technical reader who is not involved in the implementation.

**Planned figures** (generated only after real results exist):

1. **Forgetting curves:** Task A metric vs. Task B fine-tuning steps, with Task B metric for context.
2. **Retention–acquisition frontier:** Task A retention vs. Task B performance for each method.
3. **Mechanism maps:** layer/head/feature contributions with clear definitions and causal-control comparisons.
4. **Intervention ablations:** targeted vs. random/matched controls, including uncertainty and compute cost.

A short results summary should answer: **What changed? What supports the explanation? What did not work? What remains uncertain?**

<!-- When real data are available, embed generated plots here, e.g.:
![Task A retention across B fine-tuning](figures/forgetting_curve.png)
-->

## Upstream repositories

Two relatively new open-source repositories are available to Codex as **read-only references by default**. Their purpose is to inform relevant implementations and methods, not to mandate integrating them.

| Reference | Local path (edit to match your workspace) | Usage |
|---|---|---|
| Startup repository 1 | `../upstream/repo-a` | Inspect relevant techniques, APIs, and examples |
| Startup repository 2 | `../upstream/repo-b` | Inspect relevant techniques, APIs, and examples |

**Setup note:** Replace the paths above and in `AGENTS.md` with the real paths. Codex must actually be able to read those directories; listing them in documentation does not confer access. Record actual URLs, licenses, commits, and relevant implementation notes in `docs/upstream-notes.md` once verified.

## Intended repository structure

```text
.
├── AGENTS.md                 # Instructions for Codex
├── README.md                 # Research overview and findings
├── configs/                  # Training/evaluation configurations
├── src/                      # Experiments and reusable components
├── tests/                    # Automated checks and regressions
├── analysis/                 # Analysis scripts/notebooks
├── figures/                  # Generated, data-backed visuals
└── docs/
    ├── upstream-notes.md     # Verified observations about both repos
    ├── methodology.md       # Data, metrics, interventions, controls
    └── results.md           # Detailed findings and limitations
```

Directories beyond the two root Markdown files are **planned**, not claimed to exist yet.

## Getting started

For the current XSTest and SQL notebook, follow the [dedicated GPU VM setup guide](docs/vm-setup.md). It includes package installation without a virtual environment, pinned SafeTune/CircuitKIT revisions, model downloads, credentials, and the notebook's platform-specific path changes.

1. Make the two upstream repositories accessible in the Codex workspace and update their paths in `AGENTS.md` and this README.
2. Ask Codex to verify both repositories, inspect their relevant components, and save verified notes in `docs/upstream-notes.md`—without editing upstream code.
3. Choose Task A, Task B, model, datasets, evaluation metrics, and compute budget. Document them in `docs/methodology.md`.
4. Implement and validate the baseline sequential fine-tuning experiment before adding circuit discovery.
5. Add causal circuit analyses and controlled retention interventions.
6. Generate publication-quality figures and write a concise, evidence-based summary once data exist.

**The project's success criterion is not necessarily that a circuit-based method wins:** a rigorous comparison that identifies where the approach succeeds, fails, or remains inconclusive is a meaningful outcome.

## Additional model dependencies

[`requirements-additional.txt`](requirements-additional.txt) lists the optional optimized kernels used by the Qwen3.5 experiments, in addition to the dependencies installed for SafeTune and CircuitKIT:

- [`causal-conv1d`](https://github.com/Dao-AILab/causal-conv1d) supplies the causal convolution kernels.
- [`flash-linear-attention`](https://github.com/fla-org/flash-linear-attention) supplies the gated delta rule kernels.

After installing compatible PyTorch and GPU build/runtime dependencies, install from the project directory:

```bash
python -m pip install -r requirements-additional.txt
```

Follow the upstream installation requirements for your platform. These packages have not yet been validated in this project's native Windows environment; the reference PyTorch implementations remain available when the optimized kernels are absent. Record validated versions before running reproducible experiments.

## Attribution and reproducibility

The original startup repositories remain the work of their respective authors; this project will link to and credit them once their identities and licenses have been verified. Experiments should record the exact upstream revisions and any modifications. No affiliation with the startup is implied.
