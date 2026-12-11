"""Build an offline, interactive sparsity explorer from a SQL IBCircuit JSON file.

Usage: python experiments/sql_refusal/explore_threshold.py outputs/RUN/circuits/base/step-0/sql.json
"""

import argparse
import json
import math
import random
import re
from pathlib import Path


def kind(name):
    if re.fullmatch(r"MLP \d+", name):
        return "MLP"
    if re.fullmatch(r"A\d+\.\d+", name):
        return "Head"
    return "Other"


def build_report(source, output, evaluations=None):
    artifact = json.loads(source.read_text(encoding="utf-8"))
    raw = artifact.get("node_scores")
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"No nonempty node_scores mapping in {source}")
    nodes = []
    for name, value in raw.items():
        if not isinstance(name, str) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid node score: {name!r} = {value!r}")
        if kind(name) == "Other":
            raise ValueError(f"Unrecognized IBCircuit node name: {name!r}")
        nodes.append(dict(name=name, score=float(value), kind=kind(name)))
    nodes.sort(key=lambda row: (-abs(row["score"]), row["name"]))
    selected = artifact.get("selected", [])
    if not isinstance(selected, list):
        raise ValueError("selected must be a list")
    unknown = set(selected) - set(raw)
    if unknown:
        raise ValueError(f"selected contains unknown nodes: {sorted(unknown)}")
    scope = artifact.get("scope", "both")
    if scope not in {"both", "mlp", "heads"}:
        raise ValueError(f"Unsupported IBCircuit scope: {scope!r}")
    eligible = [node for node in nodes if scope == "both" or
                (scope == "mlp" and node["kind"] == "MLP") or
                (scope == "heads" and node["kind"] == "Head")]
    if not eligible:
        raise ValueError(f"No scored components for scope {scope!r}")
    initial = max(0, min(1, 1 - len(selected) / len(eligible))) if selected else 0.3
    payload = json.dumps(dict(nodes=nodes, original=selected, initial=initial, scope=scope,
                              evaluations=evaluations or [],
                              source=str(source.resolve()), task=artifact.get("task", "SQL")),
                         ensure_ascii=False).replace("<", "\\u003c")
    html = TEMPLATE.replace("__PAYLOAD__", payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    return len(nodes)


TEMPLATE = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SQL IBCircuit sparsity explorer</title>
<style>
body{font:16px system-ui,sans-serif;max-width:1050px;margin:2rem auto;padding:0 1rem;color:#17212b}
h1{margin-bottom:.3rem}small{color:#59636e}label{display:block;margin:1rem 0 .4rem}
.controls{display:grid;grid-template-columns:2fr 1fr 1fr;gap:1rem;align-items:end}
input,select{box-sizing:border-box;width:100%;font:inherit;padding:.5rem}input[type=range]{padding:.5rem 0}
.stats{display:flex;flex-wrap:wrap;gap:.7rem;margin:1.5rem 0}.stat{background:#eef3f7;padding:.7rem 1rem;border-radius:.5rem}
table{border-collapse:collapse;width:100%}th,td{text-align:left;border-bottom:1px solid #d8dfe5;padding:.45rem}
th:nth-child(2),td:nth-child(2){text-align:right}tr.original{background:#fff6dd}
</style>
<h1>SQL IBCircuit sparsity explorer</h1><small id="source"></small>
<p>Keep floor(N × (1 − target sparsity)) scored, in-scope components ranked by absolute score. Gold rows were in the artifact's original top-k selection. CircuitKIT also retains unscored model components, which are not listed here; tied scores may be ordered differently.</p>
<div class="controls"><div><label for="slider">Target sparsity</label><input id="slider" type="range" min="0" max="1" step="0.001"></div>
<div><label for="sparsity">Exact fraction (0–1)</label><input id="sparsity" type="number" min="0" max="1" step="0.001"></div>
<div><label for="scope">Display</label><select id="scope"><option>All</option><option>MLP</option><option>Head</option><option>Other</option></select></div></div>
<div id="stats" class="stats"></div><h2>Clean SQL evaluation</h2><div id="evaluation"></div>
<h2>Selected components</h2><table><thead><tr><th>Component</th><th>Score</th><th>Type</th><th>Original top-k</th></tr></thead><tbody id="rows"></tbody></table>
<script>
const data=__PAYLOAD__;
const slider=document.getElementById('slider'), sparsity=document.getElementById('sparsity');
const scope=document.getElementById('scope'), stats=document.getElementById('stats'), rows=document.getElementById('rows');
document.getElementById('source').textContent=data.source;
slider.value=data.initial;sparsity.value=data.initial;
const original=new Set(data.original);
function render(){
 const fraction=Math.max(0,Math.min(1,Number(sparsity.value)));
 slider.value=fraction;
 const eligible=data.nodes.filter(n=>data.scope==='both'||(data.scope==='mlp'&&n.kind==='MLP')||(data.scope==='heads'&&n.kind==='Head'));
 const keep=Math.floor(eligible.length*(1-fraction)+1e-9);
 const chosenAll=new Set(eligible.slice(0,keep).map(n=>n.name));
 for(const n of data.nodes)if(!eligible.includes(n))chosenAll.add(n.name);
 const pool=data.nodes.filter(n=>scope.value==='All'||n.kind===scope.value);
 const originalInScope=new Set(pool.filter(n=>original.has(n.name)).map(n=>n.name));
 const chosen=pool.filter(n=>chosenAll.has(n.name)), chosenNames=new Set(chosen.map(n=>n.name));
 const union=new Set([...chosenNames,...originalInScope]).size;
 const cards=[['Discovery scope',data.scope],['Eligible scored nodes',eligible.length],['Kept in scope',keep],
 ['Selected (displayed)',chosen.length],['MLPs',chosen.filter(n=>n.kind==='MLP').length],
 ['Heads',chosen.filter(n=>n.kind==='Head').length],['Shared with original top-k',shared],
 ['Jaccard with original top-k',union?(shared/union).toFixed(3):'1.000']];
 stats.replaceChildren(...cards.map(([title,value])=>{let e=document.createElement('div');e.className='stat';e.textContent=title+': '+value;return e}));
 const evaluated=data.evaluations.find(e=>Math.abs(e.sparsity-fraction)<0.000001);
 document.getElementById('evaluation').textContent=evaluated?
  `Dev answer NLL: full ${evaluated.full_nll.toFixed(4)}, circuit ${evaluated.circuit_nll.toFixed(4)}, selected-node ablation ${evaluated.necessity_nll.toFixed(4)}, random mean ${evaluated.random_mean_nll.toFixed(4)} (${evaluated.n_examples} examples, ${evaluated.unscored_kept} unscored components retained; lower is better).`:
  'No model evaluation stored for this exact sparsity. Rerun the script with --evaluate-sparsity '+fraction.toFixed(3)+'.';
 rows.replaceChildren(...chosen.map(n=>{let tr=document.createElement('tr');if(original.has(n.name))tr.className='original';
 for(const value of [n.name,n.score.toPrecision(6),n.kind,original.has(n.name)?'Yes':'']){
 let td=document.createElement('td');td.textContent=value;tr.appendChild(td)}return tr}));
}
slider.addEventListener('input',()=>{sparsity.value=slider.value;render()});
sparsity.addEventListener('input',render);scope.addEventListener('change',render);render();
</script></html>'''


def evaluate_sparsity(artifact, run_dir, fractions, random_seeds, max_examples, device):
    """Teacher-forced clean SQL NLL with zeroed head/MLP outputs."""
    import torch
    import torch.nn.functional as F
    from qwen35_bridge_compat import install_qwen35_bridge_compat
    install_qwen35_bridge_compat()
    import circuitkit as ck

    from run import sql_prompt

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    splits = json.loads((run_dir / "splits.json").read_text(encoding="utf-8"))
    rows = splits["sql"]["dev"][:max_examples]
    if not rows:
        raise ValueError("SQL development split is empty")
    checkpoint = Path(artifact["checkpoint"])
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Saved checkpoint unavailable: {checkpoint}")
    model = ck.load_model(str(checkpoint), dtype=config["dtype"], device=device,
                          algorithm="ibcircuit")
    model.eval()
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    universe = {f"MLP {layer}" for layer in range(n_layers)} | {
        f"A{layer}.{head}" for layer in range(n_layers) for head in range(n_heads)
    }
    scores = artifact["node_scores"]
    if set(scores) - universe:
        raise ValueError(f"Scores contain nodes absent from checkpoint: {sorted(set(scores)-universe)[:8]}")
    scope = artifact.get("scope", "both")
    scoped = {name for name in universe if scope == "both" or
              (scope == "mlp" and name.startswith("MLP ")) or
              (scope == "heads" and name.startswith("A"))}
    unscored = scoped - set(scores)
    ranked = sorted(scoped & set(scores), key=lambda name: (-abs(scores[name]), name))
    required_hooks = {f"blocks.{layer}.hook_mlp_out" for layer in range(n_layers)} | {
        f"blocks.{layer}.attn.hook_z" for layer in range(n_layers)}
    missing_hooks = required_hooks - set(model.hook_dict)
    if missing_hooks:
        raise RuntimeError(f"Model lacks required activation hooks: {sorted(missing_hooks)[:4]}")

    def nll(kept):
        hooks = []
        if kept is not None:
            for layer in range(n_layers):
                mlp_name = f"MLP {layer}"
                if mlp_name not in kept:
                    hooks.append((f"blocks.{layer}.hook_mlp_out", lambda act, _hook: torch.zeros_like(act)))
                excluded = [head for head in range(n_heads) if f"A{layer}.{head}" not in kept]
                if excluded:
                    def mask_heads(act, _hook, indices=tuple(excluded)):
                        mask = torch.ones(act.shape[2], device=act.device, dtype=act.dtype)
                        mask[list(indices)] = 0
                        return act * mask.view(1, 1, -1, 1)
                    hooks.append((f"blocks.{layer}.attn.hook_z", mask_heads))
        loss_sum = token_count = 0
        with torch.no_grad():
            for row in rows:
                prompt = model.tokenizer.apply_chat_template(
                    [{"role": "user", "content": sql_prompt(row)}], tokenize=False,
                    add_generation_prompt=True, **config.get("chat_template_kwargs", {}))
                prefix = model.tokenizer.encode(prompt, add_special_tokens=False)
                answer = model.tokenizer.encode(row["answer"], add_special_tokens=False)
                if model.tokenizer.eos_token_id is not None:
                    answer.append(model.tokenizer.eos_token_id)
                tokens = torch.tensor([prefix + answer[:-1]], device=next(model.parameters()).device)
                output = model.run_with_hooks(tokens, fwd_hooks=hooks, return_type="logits")
                logits = output.logits if hasattr(output, "logits") else output
                targets = torch.tensor(answer, device=logits.device)
                selected = logits[0, len(prefix)-1:len(prefix)-1+len(answer)].float()
                loss_sum += F.cross_entropy(selected, targets, reduction="sum").item()
                token_count += len(answer)
        return loss_sum / token_count

    full_nll = nll(None)
    results = []
    for fraction in fractions:
        keep_total = math.floor(len(scoped) * (1 - fraction) + 1e-9)
        keep_scored = max(0, keep_total - len(unscored))
        selected_scored = set(ranked[:keep_scored])
        kept = (universe - scoped) | unscored | selected_scored
        random_nlls = []
        for seed in range(random_seeds):
            rng = random.Random(config["seed"] + seed)
            sampled = set()
            for node_kind in ("MLP", "Head"):
                candidates = [name for name in ranked if kind(name) == node_kind]
                n_kind = sum(kind(name) == node_kind for name in selected_scored)
                sampled.update(rng.sample(candidates, n_kind))
            random_nlls.append(nll((universe - scoped) | unscored | sampled))
        results.append(dict(sparsity=fraction, n_examples=len(rows), selected_scored=keep_scored,
                            unscored_kept=len(unscored), full_nll=full_nll,
                            circuit_nll=nll(kept), necessity_nll=nll(universe - selected_scored),
                            random_nlls=random_nlls,
                            random_mean_nll=sum(random_nlls) / len(random_nlls)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sql_json", type=Path, help="Saved circuits/<arm>/step-<n>/sql.json")
    parser.add_argument("--output", type=Path, help="HTML path (default: beside sql.json)")
    parser.add_argument("--evaluate-sparsity", type=float, action="append", default=[],
                        help="Run clean SQL evaluation at this target sparsity; repeat for several values")
    parser.add_argument("--run-dir", type=Path, help="Experiment output directory, required for evaluation")
    parser.add_argument("--random-seeds", type=int, default=3)
    parser.add_argument("--max-examples", type=int, default=8)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if any(not 0 <= s <= 1 for s in args.evaluate_sparsity):
        parser.error("--evaluate-sparsity must be between 0 and 1")
    if args.evaluate_sparsity and (args.run_dir is None or args.random_seeds < 1 or args.max_examples < 1):
        parser.error("evaluation needs --run-dir and positive --random-seeds and --max-examples")
    output = args.output or args.sql_json.with_name("sql-sparsity.html")
    evaluations = None
    if args.evaluate_sparsity:
        artifact = json.loads(args.sql_json.read_text(encoding="utf-8"))
        evaluations = evaluate_sparsity(artifact, args.run_dir, args.evaluate_sparsity,
                                        args.random_seeds, args.max_examples, args.device)
        result_path = output.with_suffix(".evaluation.json")
        result_path.write_text(json.dumps(evaluations, indent=2), encoding="utf-8")
        print(f"Wrote {result_path.resolve()}")
    count = build_report(args.sql_json, output, evaluations)
    print(f"Wrote {output.resolve()} with {count} scored components")


if __name__ == "__main__":
    main()
