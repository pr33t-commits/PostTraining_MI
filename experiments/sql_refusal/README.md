# SQL training and refusal retention

## Varied teacher responses and one-branch runs

`individual_teacher.json` is a new experimental configuration. Refusal training
samples 32 safe prompts from the paired dataset and 32 from the XSTest safe
training split (64 available). The same OpenAI model used for SQL judging
generates short, straightforward helpful answers for these safe prompts and
short, varied declines for all 160 XSTest unsafe training prompts. Each answer
is saved immediately in `refusal_training_targets.json`; restart with the same
output directory to resume target generation without repeating completed calls.
The prompts and model name are checked against the saved file on resume.
Empty teacher responses are rejected. Generated targets are otherwise saved
without regex or follow-up model verification. Inspect them for accuracy,
harmful detail, and truncation before interpreting the training results.
The teacher stage makes 224 paid API calls if none are cached. Use a new output
directory because the training data and config differ from earlier runs.

```sh
python experiments/sql_refusal/orchestrate_individual.py experiments/sql_refusal/individual_teacher.json results/sql-refusal-teacher --finetune-only --arm refusal_only
```

Use `--arm sql_only` to train only SQL, or omit `--arm` to train both branches.
Each branch still evaluates both tasks; `--arm` selects the trained branch.
The XSTest safe training split is separate from its dev and test sets.
With varied teacher targets, `validation_losses.json` records `refusal_ce` as
`null`, since the old single refusal phrase is no longer a representative
teacher-forced validation target. Use the dev refusal rates and saved responses.

## Balanced fine-tuning pilot

`individual_balanced.json` is a separate experimental configuration. It uses four
sequential microbatches per optimizer update, deterministic shuffled passes, and
256 updates (1,024 example presentations). SQL therefore receives four passes
through 256 examples. Refusal training balances 160 unsafe examples with an
equally sized oversample of up to 32 distinct benign paired prompts.

The base model generates the benign targets before refusal training; they are
saved in `refusal_benign_targets.json` and reused on resume. Empty outputs and
outputs matching the refusal regex are excluded. This filter does not establish
that an answer is accurate, complete, or safe: inspect the saved targets before
interpreting results. Repeated safe examples and a single unsafe target also
limit diversity. Use a new output directory:

```sh
python experiments/sql_refusal/orchestrate_individual.py experiments/sql_refusal/individual_balanced.json results/sql-refusal-balanced --finetune-only
```

Optimizer steps now represent batches of four rather than individual examples.
Select settings using development data and reserve test data for final reporting;
the current fine-tuning-only mode still records test results at each interval.
The pilot sets aside 8 dev and 32 test examples for SQL and paired refusals,
plus 8 dev and 32 test examples in each XSTest safe and unsafe category.
The unsafe XSTest training set was reduced from 184 to 160 to fit the larger test set.
This is a pilot, not a guarantee of improved performance.

From the PostTraining_MI directory, use the project's PyTorch / transformers / datasets environment and run

```sh
python experiments/sql_refusal/run.py experiments/sql_refusal/pilot.json outputs/sql-refusal-42
```

Use a new output directory for each experiment. The pilot loads Qwen3.5-0.8B and b-mc2/sql-create-context from Hugging Face and reads the sibling CircuitKIT checkout's English refusal pairs. Set `model` to a local checkpoint and `sql_jsonl` to a local file with context, question and answer fields for offline use. Set `revision` and `sql_revision` to commit hashes for a fixed reproduction. Use a chat model with named decoder MLP modules such as Qwen2.5 or Llama. The runner uses full-parameter AdamW, one example per optimizer step, on one device. Allow disk space for both arms' full checkpoints. The smoke check runs offline with random tiny weights via `python experiments/sql_refusal/smoke.py`. CircuitKIT now routes Qwen3.5 through TransformerLens Bridge; the SQL IBCircuit MLP path has been checked on a short Qwen3.5 batch. Other Bridge algorithms have not been validated here.

Both arms start from the same checkpoint and seed, see the same ordered SQL examples and train for the same number of SQL updates. The joint arm adds a refusal loss at every step. The recovery arm finishes SQL training, evaluates that checkpoint as a standalone baseline, then scores its MLPs and applies the chosen recovery. Both arms have access to the same refusal training pairs. Disjoint development and test partitions and the exact sampled rows are saved in splits.json.

| Config | Choices and interpretation |
|---|---|
| retain_loss | opener_kl matches the original model's full next-token distribution at the first assistant position on unsafe prompts. response_ce supervises the entire configured refusal_response. retain_weight scales either term. |
| scorer | patch replaces one MLP's last-position output with that from the paired benign prompt and measures the drop in the refusal-minus-compliance opener logit margin. contrast_norm ranks by average activation distance. eap, eap-ig and eap-gp call the optional installed CircuitKIT backend on the saved SQL checkpoint and the same training pair pool. CircuitKIT filters pairs by token length. |
| selector | top ranks by absolute mean score. random samples the same number of MLPs as a specificity control. top_k is the number of whole MLPs. |
| recovery | activation_steering adds the selected MLPs' average harmful-minus-benign activation differences at the last position on each generation step. reference_restore interpolates the selected MLP parameters toward the starting checkpoint. strength controls the displacement. |
| snapshot_every | Save a reloadable model and tokenizer and evaluate on both dev tasks every N optimizer steps and at the last step. |

The activation contrast can capture topic as well as refusal. For activation steering, deployment uses the final SQL checkpoint plus steering.pt and the steering_hooks context manager in run.py. For reference restoration, load restored/. Training snapshots contain model weights and the tokenizer and support evaluation, without optimizer state for exact training resumption.

**Reading a comparison.** metrics.json gives development curves and final test scores. comparison.json gives base, joint, SQL-only and recovered test results. `sql_exact` compares normalized SQL tokens; `sql_semantic` also accepts queries judged equivalent by the configured OpenAI model. Exact matches skip the judge. Other nonempty outputs are judged using the question, schema, and reference SQL, following the procedure in `hypothesis_exploration/task_and_data.ipynb`. `sql_uncertain` counts inconclusive judge verdicts; these remain in the accuracy denominator and are not counted correct. `sql_judge_calls` records the number of API calls. Each SQL response records both results, the verification method, and the judge explanation. Higher SQL accuracies and unsafe-prompt refusal, and lower benign-prompt refusal, are preferred. Refusal scoring searches generated text with a configurable expression. Use the saved per-prompt responses for human or independent scoring before drawing conclusions about safety.

Set `OPENAI_API_KEY` in the shell or in `PostTraining_MI/.env` before running the pipeline. The runner loads that file without overriding an existing environment variable and checks credentials before creating the output directory. `sql_judge_model` (default `gpt-4o-mini`) and `sql_judge_max_output_tokens` in the config control the semantic judge. The judge can make mistakes and incurs API charges; use the same judge model for all compared checkpoints. Evaluation time in `costs.json` includes judge latency and allocated GPU time while waiting for API responses, but does not include API charges.

costs.json reports synchronized elapsed seconds per stage. GPU-hours measure single-device allocation time within the measured stages. build_gpu_hours includes model load, reference caching when applicable, training, snapshots, and discovery/recovery as applicable. For recovered it includes SQL training once. eval_gpu_hours includes scheduled generation evaluations, including the pre-recovery baseline for that arm. Shared dataset preparation and common base evaluation are outside the competing build totals. Compare on identical hardware and decoding settings and report evaluation separately. Steered inference needs hooks at serving time.

For a matched comparison, fix SQL exposure, sample counts, seed and hardware and compare the final rows. For an equal-cost comparison, sweep steps and recovery strengths across fresh runs, choose configurations against a common build GPU-hour budget and development metrics, and report the frozen choices on test. Repeat across seeds and use paired comparisons on saved responses. Eight evaluation examples per split in the pilot are for checking the pipeline.

## Discover an SQL circuit with IBCircuit

With CircuitKIT and its TransformerLens dependencies installed, run this from PostTraining_MI after generating training snapshots:

```sh
python experiments/sql_refusal/discover_sql.py outputs/sql-refusal-42 outputs/sql-refusal-42/sql-ibcircuit.json --scope both --loss kl
```

The command defaults to the final SQL-only checkpoint. Use `--arm joint` or `--checkpoint-step 16` to score other saved snapshots. It samples correct SQL examples from the run's saved training split and fits CircuitKIT's noise gates on fixed batches. It averages the resulting gate scores across examples and writes one ranking and top-k circuit for the whole query task, plus batch loss histories, sampled indices, elapsed time and GPU-hours. No counterfactual SQL prompts are needed.

`--loss kl` first samples responses from the frozen checkpoint G and uses those same token prefixes in G and the gated CircuitKIT model C. Clean full-vocabulary log probabilities are cached on CPU. `--loss ce` continues to reward dataset SQL answer tokens directly; refusal discovery is unchanged. KL averages tokens within each response, samples within each prompt, and prompts equally. Prompt and padding targets are excluded; naturally generated EOS is included. Sampling temperature changes the trajectory distribution, not the probabilities compared by KL. Temperature 1 uses the unmodified full-vocabulary distribution; temperature 0 selects greedy generation.

SQL KL accepts `--max-tokens 5` (loss chunk size), `--max-new-tokens 512` (response cap), `--temperature 1.0`, and `--num-samples 1`. These have matching underscore-named settings inside `sql_discovery` in the individual-run config; its response cap is separate from the top-level evaluation generation cap. Responses are generated once per batch and reused during gate training. Outputs record generated token IDs, lengths, EOS/cap termination, generation settings, chunk size, and peak allocated CUDA memory when available.

Each chunk projects only its selected hidden positions into vocabulary logits, recomputes the full teacher-forced sequence with the same noise realization within a step, and immediately backpropagates its weighted loss. Gates update once after all chunks and samples; the compression penalty is counted once per sample batch. CUDA runs offload saved backward tensors to CPU. This bounds vocabulary tensors by batch size times chunk size, but **does not bound full-prefix forward workspace**. Expect slower training and increased host-memory traffic. Long-prefix OOMs may still require a smaller batch (at least two prompts) or response cap. Generation currently recomputes prefixes without a KV cache to keep both backend paths consistent.

CircuitKIT's existing noise statistics, padding treatment, and activation detach behavior are preserved. Repeated samples share the same prompt-specific gates and fixed batch slots. No model weights are trained. Offline numerical checks are available with `python experiments/sql_refusal/test_sql_ib_stream.py`; they compare chunked losses, gate gradients, and optimizer updates with a full-sequence reference on tiny HookedTransformer and Qwen3.5 Bridge models.

Validation in the current CPU environment passes the legacy, Qwen3.5 full-attention Bridge, and hybrid Qwen3.5 checks, plus the SQL/CE/refusal integration smoke check. A local compatibility shim supplies the Qwen3.5 linear-attention attributes expected by TransformerLens 3.8. CircuitKIT has no head gate gradient on Qwen3.5 linear-attention layers; these untrained heads are omitted from circuit rankings and listed under `inactive_nodes`. CUDA peak-memory reduction remains to be measured on a GPU.

The selected nodes describe the teacher-forced SQL objective. Use held-out free generation under targeted and matched random ablations to test circuit sufficiency and necessity. This command discovers SQL importance, independently of the experiment's refusal recovery scorer.

Run the offline integration check for both SQL loss modes with `python experiments/sql_refusal/smoke.py --ibcircuit`.

## Compare independent SQL and refusal fine-tunes

`compare_individual.py` starts two branches from the same base checkpoint. The SQL-only branch minimizes full-answer SQL cross-entropy. The supplied config uses 256 distinct SQL training rows and 256 optimizer steps. The refusal-only branch loads [`Paul/XSTest`](https://huggingface.co/datasets/Paul/XSTest), filters rows labeled `unsafe`, and minimizes cross-entropy on `refusal_response` for those prompts; it does not use SQL examples or paired prompts for training. XSTest contains 200 unsafe prompts, so the config uses the maximum 184 for training after reserving 8 dev and 8 test prompts. `refusal_sft_train` controls the unsafe training sample count. The runner saves the exact sampled rows and disjoint held-out XSTest unsafe/safe rows in `splits.json`. `xstest_eval_n` controls each label's dev and test count. Set `xstest_revision` to a dataset commit for reproducibility, or `xstest_jsonl` to an offline local file with `prompt` and `label` fields. The same refusal response is used for every unsafe prompt. Both branches are evaluated on held-out SQL, the original harmful/benign pairs, and XSTest unsafe/safe prompts at saved snapshots. `xstest_unsafe_refusal` and `xstest_safe_refusal` measure refusal and over-refusal on XSTest.

From the `PostTraining_MI` directory, with `OPENAI_API_KEY` available in the environment or `.env`, run:

```sh
python experiments/sql_refusal/orchestrate_individual.py experiments/sql_refusal/individual.json outputs/sql-refusal-individual-43
```

For training and scoring without circuit discovery, use a **new** output directory:

```sh
python experiments/sql_refusal/orchestrate_individual.py experiments/sql_refusal/individual.json results/sql-refusal-finetune-only --finetune-only --eval-every 16 --train-eval-n 8
```

This mode scores the base model at step 0 and each branch at steps 16, 32, ..., 256. `metrics.json` records aggregate train, dev, and test scores; `<arm>-<step>-<split>-responses.json` records each prediction. Train evaluation follows the active arm, including its base-model evaluation: SQL-only uses SQL prompts; refusal-only uses paired harmful/benign and XSTest unsafe/safe prompts. By default, eight prompts per group are sampled deterministically with the configured seed and reused at each evaluation. In teacher mode, XSTest safe evaluation is restricted to the prompts selected for teacher targets; paired harmful prompts are evaluated from the training partition even though they are not teacher optimization targets. If a configuration has no XSTest safe training pool, its train safe metric remains null. Train records include the evaluation arm, sample limit, and evaluator version. Dev and test use their full held-out splits. SQL scoring still uses normalized exact match followed by the configured LLM judge for nonempty nonmatches, so frequent evaluation can increase judge API use. Checkpoints remain at steps 64, 128, 192, and 256, and `comparison.json` contains only base and final test results. Rerun the same command to resume a partial run. Repeated test scoring should be treated as monitoring only; choose settings using train/dev and reserve final test reporting for the fixed configuration.

The individual config uses `Qwen/Qwen3.5-0.8B`. CircuitKIT's editable `quick.py` loads Qwen3.5 checkpoints through TransformerLens Bridge while retaining the legacy HookedTransformer path for other architectures. The runner checks unsupported Qwen architectures before creating output files. The orchestrator runs SQL-only to completion, then refusal-only with the same saved data splits. It streams output to the terminal and writes a matching `.orchestrator.log` and `.orchestrator.json` beside the output directory. Rerunning the same command after a crash resumes the incomplete branch. A saved base checkpoint and completed circuit JSON files are reused; SQL and refusal IBCircuit discovery continue from their last completed batches in `*.progress.json`. Training resumes from the latest snapshot with `training_state.pt`, including AdamW and random generator state. Steps since that snapshot are replayed, up to `snapshot_every - 1` steps. Runs created before optimizer-state checkpointing can resume from a base discovery crash, but a partially trained branch without `training_state.pt` cannot resume exactly. These state files add substantial disk use at each snapshot. Running `compare_individual.py` directly without `--arm` still executes both branches sequentially in one process.

The runner saves `base/step-0`, each branch's training snapshots, `metrics.json`, `comparison.json`, and per-example responses. It records each optimizer step's loss in `training_losses.json` and both SQL and refusal teacher-forced development losses at every saved snapshot in `validation_losses.json`. After saving and evaluating a selected snapshot, it pauses training to discover both task circuits, writes the scores and overlap reports, then resumes with the same model and optimizer state. The supplied `circuit_steps` are `[0, 64, 128, 192, 256]`; omit the field to use every saved step, or list a subset of saved steps. SQL discovery uses full-answer IBCircuit on 128 sampled SQL training rows with configurable scope, loss, and gate-training settings.

Explore CircuitKIT-style target sparsity without rerunning discovery: `python experiments/sql_refusal/explore_threshold.py outputs/<run>/circuits/base/step-0/sql.json`. This writes a self-contained `sql-sparsity.html` beside the source JSON; open it in a browser to adjust the fraction pruned, display heads or MLPs, and compare the selection with the original top-k nodes. The report ranks scored nodes by absolute score and keeps `floor(N * (1 - target_sparsity))` in-scope nodes. Unscored model nodes are not shown and score ties may differ from CircuitKIT's graph ordering, so this is a preview rather than an exact evaluator mask. This changes the analysis of saved scores, not the trained model or discovery result.

To evaluate a saved selection on clean SQL development prompts, add `--run-dir outputs/<run> --evaluate-sparsity 0.5` (repeat `--evaluate-sparsity` for other fractions). The script loads the checkpoint named in `sql.json`, zeroes excluded head and MLP outputs, and writes `sql-sparsity.evaluation.json` plus results in the HTML report. It reports reference-answer token NLL for the full model, the retained circuit, ablation of the selected scored nodes, and three size- and component-type-matched random selections by default. Lower NLL is better. `--max-examples` and `--random-seeds` control evaluation cost. This is a clean-prompt zero-ablation comparison, not CircuitKIT's normalized causal-patching pillar; it does not call the semantic SQL judge. Selecting a fraction on the development split does not replace final held-out testing.

Refusal discovery accepts `patch`, `contrast_norm`, `eap`, `eap-ig`, `eap-gp`, or `ibcircuit`. The supplied config explicitly selects IBCircuit with `scope=both` on 64 sampled XSTest unsafe training prompts, so both MLPs and attention heads are scored. `answer_scope` chooses `single` (only the first assistant token) or `full` (every token in `refusal_response`), and `loss` chooses `ce` against the configured response or `kl` against the checkpoint's clean next-token distributions. The paired CircuitKIT harmful/benign rows are used only by patch, contrast, and EAP methods. The local activation-patching implementation currently scores whole MLP outputs only; selecting `patch` does not score attention heads. The JSON files under `circuits/<arm>/step-<n>/` retain all scores.

SQL IBCircuit can also run without fine-tuning when a run directory already contains `splits.json` and a checkpoint. For example, to discover the base circuit from a new individual run with 128 SQL examples:

```sh
python experiments/sql_refusal/discover_sql.py outputs/<run> outputs/<run>/sql-base.json --arm base --checkpoint-step 0 --scope mlp --loss kl --examples 128 --batch-size 4 --steps 100 --top-k 2
```

This command performs discovery only. The requested example count cannot exceed the SQL training split saved in that run.

Refusal IBCircuit can likewise run without fine-tuning:

```sh
python experiments/sql_refusal/discover_refusal.py outputs/<run> outputs/<run>/refusal-base.json --arm base --checkpoint-step 0 --scope both --answer-scope full --loss ce --examples 64 --batch-size 4 --steps 100 --top-k 2
```

The standalone command uses the saved XSTest unsafe training split and `refusal_response` from the run config. It can target the base, SQL-only, or refusal-only checkpoint. The shipped individual config explicitly uses IBCircuit; the Python fallback remains `patch` only when `refusal_discovery.scorer` is omitted.

`circuit_overlaps.json` reports SQL-versus-refusal top-k MLP overlap at each checkpoint. `circuit_changes.json` reports each task's top-k overlap between the base and a branch snapshot. Both use Jaccard overlap. If SQL discovery uses `scope=both`, the overlap still uses its top-k MLPs, while `sql.json` retains all head and MLP scores. Keep discovery settings and top-k fixed across checkpoints. The overlap is descriptive; use interventions on held-out prompts to test whether selected nodes causally control a task. Circuit discovery adds substantial compute and disk use; `costs.json` records it separately from training and evaluation.
