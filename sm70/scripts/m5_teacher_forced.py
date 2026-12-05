#!/usr/bin/env python3
"""Teacher-forced logprob comparison for Flint, on this repo's build or a
reference build; imports only vllm, torch and stdlib, so one code path builds
the reference envelope and gates ours. Flint's greedy output flips on last-bit
differences (MoE top-6/256 routing), so fixed sequences are scored: decode
(forced via ForceRefLogitsProcessor; raw_logprobs) and prefill (one pass).
Subcommands (TP workers spawn, so all work runs under __main__):
  gen      --model M --set K --out-dir D [--n 64]  -> D/setK.json
  score    --model M (--seqs-dir D | --seqs F) --out-dir O --name N
           --mode eager|graphs [--decode] [--prefill] -> O/setK/N.json
  compare  A.json B.json [--metric decode|prefill]
  envelope --scores-dir O --out env.json [--pairs P ...]
  greedy, compare-greedy, seqs-from-golden: free-run evidence (T4b, T5)
Each score file comes from its own engine instance; gate rules: GATE_*,
effective_anchor(). --hf-overrides selects FlintSm70ForCausalLM (this repo's build only).
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import sys

# vllm is only needed by gen/score; envelope/compare run anywhere. This
# repo's build has the V2 logits-processor API; the fork has the V1 API.
try:
    import torch
except ImportError:  # pragma: no cover - plain-python envelope/compare
    torch = None
try:
    from vllm.v1.worker.gpu.sample.logits_processor import (
        LogitsProcessor as V2LogitsProcessor,
    )
except ImportError:
    V2LogitsProcessor = None
try:
    from vllm.v1.sample.logits_processor import LogitsProcessor as V1LogitsProcessor
    from vllm.v1.sample.logits_processor.builtin import process_dict_updates
except ImportError:
    V1LogitsProcessor = None
    process_dict_updates = None

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
MODULE_NAME = "m5_teacher_forced"
# Loaded by FQCN in the engine core and every TP worker (module on sys.path
# and PYTHONPATH, see ensure_importable), the same way on both stacks.
FORCE_FQCN = f"{MODULE_NAME}:ForceRefLogitsProcessor"
FORCE_KEY = "m5_force"  # SamplingParams.extra_args key: reference token ids

PROMPT_SETS = {
    0: [
        "def quicksort(xs):",
        "The capital of France is",
        "Explain the CAP theorem in one sentence.",
        "1, 1, 2, 3, 5, 8,",
        "SELECT name FROM users WHERE",
        "Translate to German: good morning",
        "Write a haiku about V100 GPUs.",
        "The derivative of x**3 is",
    ],
    1: [
        "import numpy as np\n\ndef softmax(x):",
        "The largest planet in the solar system is",
        "Summarize the plot of Hamlet in one sentence.",
        "2, 4, 8, 16, 32,",
        "CREATE TABLE orders (",
        "Translate to French: thank you very much",
        "Write a limerick about a cat.",
        "The integral of 1/x is",
    ],
    2: [
        "fn main() {",
        "Water boils at sea level at",
        "List three uses of a hash map.",
        "a, c, e, g, i,",
        'git commit -m "',
        "Translate to Spanish: where is the library",
        "Write a short poem about the ocean.",
        "The square root of 144 is",
    ],
}
PROMPTS = PROMPT_SETS[0]

METRICS = ("decode", "prefill")
# pair -> (score name A, score name B) inside O/setK/
# eager_vs_eager: two separate eager engine instances (engine-instance
# nondeterminism, e.g. startup autotuning); reported, not used by any gate.
# eager_vs_graphsonly: eager vs mode NONE + FULL CUDA graphs (no Inductor),
# the anchor of T4e; optional, built only when its graphsonly files exist.
PAIRS = {
    "eager_vs_graphs": ("eager", "graphs"),
    "fused_vs_unfused": ("eager", "unfused"),
    "eager_vs_eager": ("eager", "eager2"),
    "eager_vs_graphsonly": ("eager", "graphsonly"),
}
OPTIONAL_PAIRS = ("eager_vs_graphsonly",)
# ---- Gate constants. The tests and `envelope` read these module globals at
# call time.
GATE_MEAN_FACTOR = 1.5  # ours mean <= GATE_MEAN_FACTOR x anchor mean
GATE_MAX_FACTOR = 1.5  # ours max <= GATE_MAX_FACTOR x anchor max (both metrics)
# ours count > OVER_1_0 <= max(1, ceil(GATE_COUNT_FACTOR x anchor count))
GATE_COUNT_FACTOR = 1.5
# Pooled-mean gate (T4a/T4d/T7, on top of the per-set gates): ours
# n-weighted mean over all sets <= POOLED_FACTOR x the reference pooled mean for
# the pair and metric. It catches a 1% MoE decode bias that the per-set gates
# miss. Never raise it: a build that trips it below POOLED_INVESTIGATE is a
# real numeric change to investigate.
POOLED_FACTOR = 1.25
POOLED_INVESTIGATE = 1.30
FACTOR = GATE_MEAN_FACTOR  # the T4_ENVELOPE_FACTOR the tests assert on
ANCHOR_REDUCE = max  # anchor = ANCHOR_REDUCE over the per-set mean / max
# Which reference pair anchors each gate (T4d: ours graphs vs reference
# graphs; T5's near-tie rule reuses T4d's).
GATE_ANCHOR_PAIR = {"T4a": "eager_vs_graphs", "T4d": "eager_vs_graphs",
                    "T4e": "eager_vs_graphsonly", "T7": "fused_vs_unfused"}
NOISE_PAIR = "eager_vs_eager"  # engine-instance noise, printed on every line
OVER = 0.1  # nats; count of tokens above this is always reported
OVER_1_0 = 1.0  # nats; count of tokens above this is gated (GATE_COUNT_FACTOR)
EPS = 1e-6  # absolute slack on the gate
MIN_SETS = 3


class ForcingError(RuntimeError):
    """The generated tokens are not the reference: forcing did not work."""


class EnvelopeError(ValueError):
    """The envelope cannot anchor this gate (missing pair or fields)."""


# --------------------------------------------------------------------------
# Forced decoding
# --------------------------------------------------------------------------
def validate_force_params(sampling_params) -> None:
    """Reject a malformed forced reference at request admission."""
    ref = (sampling_params.extra_args or {}).get(FORCE_KEY)
    if ref is None:
        return
    if not isinstance(ref, (list, tuple)) or not ref or not all(
        isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in ref
    ):
        raise ValueError(f"extra_args[{FORCE_KEY!r}] must be a non-empty list of token ids")
    if sampling_params.max_tokens is not None and sampling_params.max_tokens > len(ref):
        raise ValueError(
            f"max_tokens {sampling_params.max_tokens} > forced reference length {len(ref)}"
        )


def force_rows(logits, rows: list[int], toks: list[int]):
    """Set each row in ``rows`` to -inf except its token in ``toks`` (0)."""
    if not rows:
        return logits
    r = torch.tensor(rows, dtype=torch.long).to(logits.device)
    t = torch.tensor(toks, dtype=torch.long).to(logits.device)
    logits[r] = float("-inf")
    logits[r, t] = 0.0
    return logits


class ForceRefV2LogitsProcessor(V2LogitsProcessor or object):
    """V2 logits processor that forces a fixed continuation.

    A request opts in with ``SamplingParams(extra_args={"m5_force": ids})``.
    A logits row samples output token number
    ``total_len - prompt_len + local_pos`` of its request slot. Its row is
    set to -inf except the reference token for that step (0), so greedy
    sampling picks exactly the reference. The sampler applies custom
    processors after the raw logprobs are taken. Rows without the key, or
    past the end of their reference, are left untouched.
    """

    @classmethod
    def validate_params(cls, sampling_params):
        validate_force_params(sampling_params)

    def __init__(self, vllm_config, req_states):
        self.req_states = req_states
        # request slot -> reference ids
        self.forced: dict[int, list[int]] = {}

    def add_request(self, req_idx: int, sampling_params) -> bool:
        ref = (getattr(sampling_params, "extra_args", None) or {}).get(FORCE_KEY)
        if ref is None:
            self.forced.pop(req_idx, None)  # the slot may be reused
            return False
        self.forced[req_idx] = list(ref)
        return True

    def targets(self, ctx) -> tuple[list[int], list[int]]:
        """(rows, tokens) to force at this step."""
        slots = ctx.expanded_idx_mapping.long()
        rs = self.req_states
        steps = rs.total_len.gpu[slots] - rs.prompt_len.gpu[slots]
        steps = (steps + ctx.expanded_local_pos).tolist()
        rows, toks = [], []
        for row, (slot, step) in enumerate(zip(slots.tolist(), steps)):
            ref = self.forced.get(slot)
            if ref is not None and step < len(ref):
                rows.append(row)
                toks.append(ref[step])
        return rows, toks

    def apply(self, logits, ctx):
        if not self.forced:
            return logits
        return force_rows(logits, *self.targets(ctx))


class ForceRefV1LogitsProcessor(V1LogitsProcessor or object):
    """V1 (fork) batch-level version of ForceRefV2LogitsProcessor.

    The step index is the length of the request's running output-token list
    (the list vLLM hands over in BatchUpdate.added; with async scheduling
    the runner replaces the -1 placeholders before the processors run).
    Not argmax-invariant, so the sampler applies it for greedy requests too.
    """

    @classmethod
    def validate_params(cls, sampling_params):
        validate_force_params(sampling_params)

    def __init__(self, vllm_config, device, is_pin_memory):
        self.device = device
        # batch index -> (reference ids, live output-token list)
        self.forced: dict[int, tuple[list[int], list[int]]] = {}

    def is_argmax_invariant(self) -> bool:
        return False

    @staticmethod
    def _new_state(params, prompt_tok_ids, output_tok_ids):
        extra = getattr(params, "extra_args", None) or {}
        ref = extra.get(FORCE_KEY)
        return None if ref is None else (list(ref), output_tok_ids)

    def update_state(self, batch_update) -> None:
        process_dict_updates(self.forced, batch_update, self._new_state)

    def targets(self) -> tuple[list[int], list[int]]:
        """(rows, tokens) to force at this step."""
        rows, toks = [], []
        for row, (ref, out) in sorted(self.forced.items()):
            step = len(out)
            if step < len(ref):
                rows.append(row)
                toks.append(ref[step])
        return rows, toks

    def apply(self, logits):
        if not self.forced:
            return logits
        return force_rows(logits, *self.targets())


# The processor FORCE_FQCN names: the API this vllm has.
ForceRefLogitsProcessor = (
    ForceRefV2LogitsProcessor
    if V2LogitsProcessor is not None or V1LogitsProcessor is None
    else ForceRefV1LogitsProcessor
)


def ensure_importable() -> None:
    """Make FORCE_FQCN importable here and in every spawned/forked process."""
    d = str(SCRIPTS_DIR)
    if d not in sys.path:
        sys.path.insert(0, d)
    pp = os.environ.get("PYTHONPATH", "")
    if d not in pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = d + (os.pathsep + pp if pp else "")


def scoring_llm_kwargs(max_num_seqs: int = 1) -> dict:
    """LLM(...) kwargs every scoring run uses, on both stacks."""
    ensure_importable()
    return {
        "logits_processors": [FORCE_FQCN],
        "logprobs_mode": "raw_logprobs",
        "enable_prefix_caching": False,
        "max_num_seqs": max_num_seqs,
    }


def seqs_sha256(seqs: list[dict]) -> str:
    blob = json.dumps([[s["start"], s["ids"]] for s in seqs], separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def _decode_params(seq: dict):
    from vllm import SamplingParams

    ref = list(seq["ids"][seq["start"]:])
    return SamplingParams(
        temperature=0, max_tokens=len(ref), logprobs=1, ignore_eos=True,
        extra_args={FORCE_KEY: ref},
    )


def decode_record(seq: dict, out) -> dict:
    """Forced-decode result of one sequence; raises ForcingError if the
    generated ids are not the reference."""
    c = out.outputs[0]
    ref = list(seq["ids"][seq["start"]:])
    got = list(c.token_ids)
    if got != ref:
        pos = next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), min(len(got), len(ref)))
        raise ForcingError(
            f"forcing failed for {seq.get('prompt', '')[:40]!r}: generated {len(got)} tokens, "
            f"reference {len(ref)}, first difference at {pos}"
        )
    if c.logprobs is None or len(c.logprobs) != len(ref):
        raise ForcingError("no per-step logprobs returned (logprobs=1 required)")
    lp, top1, top1_lp = [], [], []
    for tok, step in zip(ref, c.logprobs):
        lp.append(float(step[tok].logprob))
        best_tok, best = min(step.items(), key=lambda kv: (kv[1].rank, kv[0]))
        top1.append(int(best_tok))
        top1_lp.append(float(best.logprob))
    return {"decode": lp, "decode_top1": top1, "decode_top1_logprob": top1_lp}


def forced_decode(llm, seqs: list[dict], one_at_a_time: bool = True) -> list[dict]:
    """Forced-decode every sequence. one_at_a_time: one generate() per
    sequence, so M=1 at every step regardless of max_num_seqs."""
    prompts = [{"prompt_token_ids": list(s["ids"][: s["start"]])} for s in seqs]
    if one_at_a_time:
        outs = [llm.generate([p], _decode_params(s))[0] for p, s in zip(prompts, seqs)]
    else:
        outs = llm.generate(prompts, [_decode_params(s) for s in seqs])
    return [decode_record(s, o) for s, o in zip(seqs, outs)]


def prefill_scores(llm, seqs: list[dict]) -> list[list[float]]:
    from vllm import SamplingParams

    outs = llm.generate(
        [{"prompt_token_ids": s["ids"]} for s in seqs],
        SamplingParams(max_tokens=1, prompt_logprobs=1),
    )
    return [
        [float(o.prompt_logprobs[i][s["ids"][i]].logprob) for i in range(s["start"], len(s["ids"]))]
        for s, o in zip(seqs, outs)
    ]


def score_seqs(llm, seqs: list[dict], decode=True, prefill=True, one_at_a_time=True) -> dict:
    """Score one prompt set with an already built LLM."""
    # The prompt rides along so a score file can be matched by prompt (T5).
    recs = [{"prompt": s["prompt"]} if "prompt" in s else {} for s in seqs]
    if decode:
        for r, d in zip(recs, forced_decode(llm, seqs, one_at_a_time)):
            r.update(d)
    if prefill:
        for r, p in zip(recs, prefill_scores(llm, seqs)):
            r["prefill"] = p
    return {"seqs_sha256": seqs_sha256(seqs), "seqs": recs}


def metric(score: dict, name: str) -> list[list[float]]:
    try:
        return [r[name] for r in score["seqs"]]
    except KeyError:
        raise KeyError(f"score file has no {name!r} metric (score with --{name})") from None


def top1_disagreements(score: dict) -> tuple[int, int]:
    """(steps whose raw top-1 is not the forced token, steps)."""
    n = bad = 0
    for r in score["seqs"]:
        ref_lp = r.get("decode") or []
        for lp, t1lp in zip(ref_lp, r.get("decode_top1_logprob") or []):
            n += 1
            bad += t1lp > lp
    return bad, n


# --------------------------------------------------------------------------
# Statistics, envelope and gate
# --------------------------------------------------------------------------
def stats(sa: list[list[float]], sb: list[list[float]]) -> dict:
    """n / mean / max |dlogprob|, the counts above OVER and OVER_1_0 nats,
    and seq_mean_max: the largest per-sequence mean (the noise scale a
    single-sequence check is gated against)."""
    if len(sa) != len(sb):
        raise ValueError(f"different sequence counts: {len(sa)} vs {len(sb)}")
    d, seq_means = [], []
    for i, (xa, xb) in enumerate(zip(sa, sb)):
        if len(xa) != len(xb):
            raise ValueError(f"sequence {i}: {len(xa)} vs {len(xb)} scored tokens")
        ds = []
        for x, y in zip(xa, xb):
            diff = 0.0 if x == y else abs(x - y)
            ds.append(math.inf if math.isnan(diff) else diff)
        if ds:
            seq_means.append(sum(ds) / len(ds))
        d += ds
    if not d:
        raise ValueError("no scored tokens to compare")
    return {"n": len(d), "mean": sum(d) / len(d), "max": max(d),
            "over_0_1": sum(x > OVER for x in d), "over_1_0": sum(x > OVER_1_0 for x in d),
            "seq_mean_max": max(seq_means)}


def _set_id(path: pathlib.Path) -> int:
    m = re.fullmatch(r"set(\d+)(?:\.json)?", path.name)
    if m is None:
        raise ValueError(f"{path}: expected a name like set0 or set0.json")
    return int(m.group(1))


def load_seq_sets(seqs_dir) -> dict[int, list[dict]]:
    """{set id: seqs} from DIR/setK.json."""
    files = sorted(pathlib.Path(seqs_dir).glob("set*.json"), key=_set_id)
    if not files:
        raise FileNotFoundError(f"no set*.json in {seqs_dir}")
    return {_set_id(f): json.loads(f.read_text())["seqs"] for f in files}


def load_scores(scores_dir, name: str) -> dict[int, dict]:
    """{set id: score} from DIR/setK/NAME.json."""
    out = {}
    for d in sorted(pathlib.Path(scores_dir).glob("set*"), key=_set_id):
        f = d / f"{name}.json"
        if not f.is_file():
            raise FileNotFoundError(f"missing {f}")
        out[_set_id(d)] = json.loads(f.read_text())
    if not out:
        raise FileNotFoundError(f"no set*/ directories in {scores_dir}")
    return out


def anchor_of(per_set: dict) -> dict:
    """Anchor = ANCHOR_REDUCE (max) over sets of the per-set mean and max;
    the counts above OVER and OVER_1_0 are the max over sets."""
    vals = list(per_set.values())
    anchor = {"mean": ANCHOR_REDUCE(v["mean"] for v in vals),
              "max": ANCHOR_REDUCE(v["max"] for v in vals),
              "over_0_1": max(v["over_0_1"] for v in vals),
              "over_1_0": max(v["over_1_0"] for v in vals)}
    if all("seq_mean_max" in v for v in vals):
        anchor["seq_mean_max"] = max(v["seq_mean_max"] for v in vals)
    if all("n" in v for v in vals):
        anchor["pooled_mean"] = pooled_mean(vals)
    return anchor


def pooled_mean(per_set_stats) -> float:
    """The n-weighted mean |dlogprob| over sets (all scored tokens pooled)."""
    vals = list(per_set_stats)
    return sum(v["mean"] * v["n"] for v in vals) / sum(v["n"] for v in vals)


def pooled_gate(ours_by_set: dict, anchor: dict, factor=None) -> tuple[str, list[str]]:
    """The pooled-mean gate: (verdict text, failures). anchor is an effective
    anchor (carries pooled_mean, or the gate fails closed)."""
    f = POOLED_FACTOR if factor is None else factor
    if "pooled_mean" not in anchor:
        msg = ("pooled: the envelope predates the pooled-mean gate (no pooled_mean): "
               + REBUILD_HINT)
        return msg + " -> FAIL", [msg]
    ours = pooled_mean(ours_by_set.values())
    ref = anchor["pooled_mean"]
    ratio = ours / ref if ref > 0 else (0.0 if ours == 0 else math.inf)
    limit = f * ref + EPS
    ok = ours <= limit
    text = (f"pooled over {len(ours_by_set)} sets: ours mean={ours:.4g} | reference pooled "
            f"mean={ref:.4g} | ratio {ratio:.3f} | limit {f}x = {limit:.4g}")
    if ok:
        return text + " -> PASS", []
    bad = f"pooled mean {ours:.4g} > {f} x reference pooled {ref:.4g} (ratio {ratio:.3f})"
    if ratio < POOLED_INVESTIGATE:
        bad += (f"; under {POOLED_INVESTIGATE}x: investigate as a real numeric change, "
                "never raise POOLED_FACTOR")
    return text + " -> FAIL: " + bad, [bad]


def envelope_from_scores(scores: dict, pairs=None, min_sets: int = MIN_SETS) -> dict:
    """scores: {name: {set id: score}} -> envelope dict for `pairs`
    (default: all PAIRS, the OPTIONAL_PAIRS only when their scores are
    there). Per pair and metric: per-set n/mean/max/count>0.1/count>1.0 and
    the anchor."""
    pairs = list(pairs or [p for p in PAIRS if p not in OPTIONAL_PAIRS
                           or all(n in scores for n in PAIRS[p])])
    unknown = [p for p in pairs if p not in PAIRS]
    if unknown:
        raise ValueError(f"unknown pairs {unknown}; have {sorted(PAIRS)}")
    names = sorted({n for p in pairs for n in PAIRS[p]})
    missing = [n for n in names if n not in scores]
    if missing:
        raise FileNotFoundError(f"no scores named {missing}")
    sets = sorted(scores[names[0]])
    for n in names:
        if sorted(scores[n]) != sets:
            raise ValueError(f"{n}: sets {sorted(scores[n])} != {sets}")
    if len(sets) < min_sets:
        raise ValueError(f"calibrate over >= {min_sets} prompt sets, found {sets}")
    env = {"gate": {"mean_factor": GATE_MEAN_FACTOR, "max_factor": GATE_MAX_FACTOR,
                    "count_factor": GATE_COUNT_FACTOR,
                    "anchor": f"{ANCHOR_REDUCE.__name__} over sets; max and count>1.0 "
                              "also over metrics (effective_anchor)",
                    "provisional": True},
           "over": OVER, "over_1_0": OVER_1_0, "sets": {}, "pairs": {}}
    for k in sets:
        shas = {scores[n][k].get("seqs_sha256") for n in names}
        if len(shas) != 1 or None in shas:
            raise ValueError(f"set{k}: score files were made from different sequences")
        env["sets"][str(k)] = {"seqs_sha256": shas.pop()}
    for pair in pairs:
        a, b = PAIRS[pair]
        env["pairs"][pair] = {}
        for m in METRICS:
            if not all(m in r for n in (a, b) for k in sets for r in scores[n][k]["seqs"]):
                continue  # metric not scored (e.g. decode-only runs)
            per_set = {str(k): stats(metric(scores[a][k], m), metric(scores[b][k], m))
                       for k in sets}
            env["pairs"][pair][m] = {"per_set": per_set, "anchor": anchor_of(per_set)}
    return env


def default_pairs(scores_dir) -> list[str]:
    """PAIRS to build from DIR: every required pair, plus each optional pair
    whose B scores exist in any set (then every set must have them)."""
    root = pathlib.Path(scores_dir)
    return [p for p in PAIRS if p not in OPTIONAL_PAIRS
            or any(root.glob(f"set*/{PAIRS[p][1]}.json"))]


def build_envelope(scores_dir, min_sets: int = MIN_SETS, pairs=None) -> dict:
    """Envelope from DIR/setK/NAME.json (NAME per PAIRS)."""
    pairs = list(pairs or default_pairs(scores_dir))
    names = sorted({n for p in pairs if p in PAIRS for n in PAIRS[p]})
    return envelope_from_scores({n: load_scores(scores_dir, n) for n in names},
                                pairs, min_sets)


REBUILD_HINT = ("rebuild it from the reference scores (CPU only, seconds): "
                "`m5_teacher_forced.py envelope --scores-dir <reference scores> --out <envelope>`")


def effective_anchor(env: dict, pair: str, metric: str, scores_dir=None) -> dict:
    """The gate anchor for (pair, metric): mean and the count
    above OVER from this metric's anchor; max and the count above OVER_1_0
    over ALL the pair's metrics (decode and prefill), because the single
    fragile MoE routing position lands in whichever metric it happens to hit.

    Fails closed (EnvelopeError) when the envelope lacks the pair or metric,
    or predates the over_1_0 counts. scores_dir (the reference scores) only makes
    the missing-pair message name the missing files."""
    by_metric = (env.get("pairs") or {}).get(pair)
    if not by_metric:
        a, b = PAIRS.get(pair, ("?", "?"))
        msg = (f"the envelope has no {pair!r} pair; it needs the reference scores "
               f"setK/{a}.json and setK/{b}.json for every set")
        if scores_dir is not None:
            root = pathlib.Path(scores_dir)
            sets = sorted(root.glob("set*"), key=_set_id) if root.is_dir() else []
            gone = [str(d / f"{n}.json") for d in sets for n in (a, b)
                    if not (d / f"{n}.json").is_file()]
            msg += f"; missing: {', '.join(gone) or 'none (envelope is stale)'}"
        raise EnvelopeError(f"{msg}. Score them (docs/checks.md#gpu-gate), then "
                            + REBUILD_HINT)
    if metric not in by_metric:
        raise EnvelopeError(f"the envelope's {pair!r} pair has no {metric!r} metric "
                            f"(has {sorted(by_metric)})")
    anchors = {m: e["anchor"] for m, e in by_metric.items()}
    stale = sorted(m for m, an in anchors.items() if "over_1_0" not in an)
    if stale:
        raise EnvelopeError(
            f"the envelope predates the >{OVER_1_0}-nat count gate (no over_1_0 in the "
            f"{pair} {'/'.join(stale)} anchor): " + REBUILD_HINT)
    eff = {"mean": anchors[metric]["mean"],
           "max": max(an["max"] for an in anchors.values()),
           "over_0_1": anchors[metric]["over_0_1"],
           "over_1_0": max(an["over_1_0"] for an in anchors.values()),
           "max_over": sorted(anchors),
           # Each metric's own anchor max, printed so the union is visible.
           "max_by_metric": {m: an["max"] for m, an in sorted(anchors.items())}}
    if "pooled_mean" in anchors[metric]:
        eff["pooled_mean"] = anchors[metric]["pooled_mean"]
    return eff


def sequence_anchor(env: dict, pair: str, metric: str) -> dict:
    """The gate anchor for a check over ONE sequence (T5 rule (b)):
    mean = the reference's largest per-sequence mean for (pair, metric)
    (a 64-token mean is noisier than a 512-token set mean); max and the count
    above OVER_1_0 as effective_anchor (union over the pair's metrics).
    Fails closed on an envelope without seq_mean_max."""
    eff = effective_anchor(env, pair, metric)
    raw = env["pairs"][pair][metric]["anchor"]
    if "seq_mean_max" not in raw:
        raise EnvelopeError(f"the envelope predates per-sequence anchors (no seq_mean_max "
                            f"in the {pair} {metric} anchor): " + REBUILD_HINT)
    return {**eff, "mean": raw["seq_mean_max"], "mean_basis": "per-sequence"}


def count_limit(anchor_count: int, factor=None) -> int:
    """Allowed count of tokens above OVER_1_0: max(1, ceil(factor x anchor))."""
    f = GATE_COUNT_FACTOR if factor is None else factor
    return max(1, math.ceil(f * anchor_count - 1e-9))


def gate_limits(anchor: dict) -> dict:
    """The effective limits of gate_failures for this anchor."""
    return {"mean": GATE_MEAN_FACTOR * anchor["mean"] + EPS,
            "max": GATE_MAX_FACTOR * anchor["max"] + EPS,
            "over_1_0": count_limit(anchor["over_1_0"])}


def gate_failures(ours: dict, anchor: dict, mean_factor=None, max_factor=None,
                  count_factor=None) -> list[str]:
    """Gate (defaults: the GATE_* constants): ours mean <= mean_factor x
    anchor mean, ours max <= max_factor x anchor max, and ours count above
    OVER_1_0 <= max(1, ceil(count_factor x anchor count)). `anchor` must come
    from effective_anchor(); any other anchor (an old envelope's, or one
    metric's raw anchor) fails closed. Returns the breaches (empty = pass)."""
    if "over_1_0" not in anchor:
        return [f"anchor has no over_1_0 count (envelope built before the "
                f">{OVER_1_0}-nat count gate): " + REBUILD_HINT]
    if "max_over" not in anchor:
        return [("anchor is one metric's raw envelope anchor: build the gate anchor with "
                 "m5_teacher_forced.effective_anchor(env, pair, metric)")]
    factors = {"mean": GATE_MEAN_FACTOR if mean_factor is None else mean_factor,
               "max": GATE_MAX_FACTOR if max_factor is None else max_factor}
    bad = []
    for key, f in factors.items():
        limit = f * anchor[key] + EPS
        if not ours[key] <= limit:
            bad.append(f"{key} {ours[key]:.4g} > {f} x anchor {anchor[key]:.4g}")
    over = ours.get("over_1_0")
    limit = count_limit(anchor["over_1_0"], count_factor)
    if over is None or not over <= limit:
        bad.append(f">{OVER_1_0} count {over} > {limit} = max(1, ceil("
                   f"{GATE_COUNT_FACTOR if count_factor is None else count_factor} x "
                   f"anchor {anchor['over_1_0']}))")
    return bad


def _brief(name: str, s: dict | None) -> str:
    if s is None:
        return f"{name} n/a"
    n = f"/{s['n']}" if "n" in s else ""
    over = f" >{OVER_1_0}={s['over_1_0']}" if "over_1_0" in s else ""
    return (f"{name} mean={s['mean']:.4g} max={s['max']:.4g} "
            f">{OVER}={s['over_0_1']}{n}{over}")


def limits_text(anchor: dict) -> str:
    """The effective limits, spelled out for a verdict line."""
    if "over_1_0" not in anchor or "max_over" not in anchor:
        return "limits n/a (not an effective anchor)"
    lim = gate_limits(anchor)
    by = anchor.get("max_by_metric") or {}
    over = (", ".join(f"{m} {v:.4g}" for m, v in by.items())
            if by else "+".join(anchor["max_over"]))
    basis = (" reference per-sequence max mean" if anchor.get("mean_basis") == "per-sequence"
             else "")
    return (f"limits mean<={lim['mean']:.4g} ({GATE_MEAN_FACTOR}x{basis}), "
            f"max<={lim['max']:.4g} ({GATE_MAX_FACTOR}x max over {over}), "
            f">{OVER_1_0}<={lim['over_1_0']} "
            f"(max(1, ceil({GATE_COUNT_FACTOR}x{anchor['over_1_0']})))")


def gate_line(tag: str, label: str, m: str, k, ours: dict, anchor: dict,
              ours_noise: dict | None = None, ref_noise: dict | None = None,
              ) -> tuple[str, list[str]]:
    """One verdict line: ours, ours-instance-noise (ours_eager_vs_eager, this
    set), the reference's instance noise (ref_eager_vs_eager anchor), the gate
    anchor and the effective limits, with the counts above OVER and OVER_1_0
    nats."""
    bad = gate_failures(ours, anchor)
    line = (
        f"{tag} {label} {m} set{k}: {_brief('ours', ours)} | "
        f"{_brief('ours_eager_vs_eager', ours_noise)} | "
        f"{_brief('ref_eager_vs_eager', ref_noise)} | {_brief('anchor', anchor)} | "
        f"{limits_text(anchor)} -> "
        + ("PASS" if not bad else "FAIL: " + "; ".join(bad))
    )
    return line, bad


# --------------------------------------------------------------------------
# Golden sequences (T5 near-tie rule)
# --------------------------------------------------------------------------
def golden_seqs(golden: list[dict], match: str | None = None) -> list[dict]:
    """Golden greedy records -> scorable seqs (prompt ids + golden tokens),
    in golden order; `match` keeps prompts containing that substring."""
    seqs = []
    for g in golden:
        if match and match not in g["prompt"]:
            continue
        ids = list(g["prompt_token_ids"])
        seqs.append({"prompt": g["prompt"], "start": len(ids),
                     "ids": ids + list(g["token_ids"])})
    return seqs


MATCH_MAX_SUBSETS = 200_000


def match_scored_seqs(seqs: list[dict], score: dict) -> dict[str, dict]:
    """{prompt: score record} for a score file made from a subset of `seqs`
    (in order, e.g. seqs-from-golden --match), matched by prompt when the
    records carry one, else by seqs_sha256 over order-preserving subsets.
    The subset's seqs_sha256 must equal the file's either way, so the ids
    are the same; {} when nothing matches."""
    import itertools

    recs, want = score.get("seqs") or [], score.get("seqs_sha256")
    if not recs or want is None:
        return {}
    if all("prompt" in r for r in recs):
        by_prompt = {s["prompt"]: s for s in seqs}
        sub = [by_prompt.get(r["prompt"]) for r in recs]
        if None in sub or seqs_sha256(sub) != want:
            return {}
        return {r["prompt"]: r for r in recs}
    if len(recs) > len(seqs) or math.comb(len(seqs), len(recs)) > MATCH_MAX_SUBSETS:
        return {}
    for idx in itertools.combinations(range(len(seqs)), len(recs)):
        sub = [seqs[i] for i in idx]
        if seqs_sha256(sub) == want:
            return {s["prompt"]: r for s, r in zip(sub, recs)}
    return {}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _llm(a, **extra):
    from vllm import LLM

    kw = dict(
        model=a.model, tensor_parallel_size=a.tp, dtype="half",
        max_model_len=8192, max_num_seqs=1, gpu_memory_utilization=a.gpu_util,
        enable_prefix_caching=False,
    )
    if a.hf_overrides:
        kw["hf_overrides"] = json.loads(a.hf_overrides)
    kw.update(extra)
    return LLM(**kw)


def _close(llm):
    import gc

    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:  # noqa: BLE001 - best effort; memory is checked by the caller
        pass
    del llm
    gc.collect()


def cmd_gen(a):
    from vllm import SamplingParams

    sets = a.set or [0]
    for k in sets:
        if k not in PROMPT_SETS:
            raise SystemExit(f"unknown prompt set {k}; have {sorted(PROMPT_SETS)}")
    if a.out and len(sets) != 1:
        raise SystemExit("--out takes one --set; use --out-dir for several")
    llm = _llm(a, enforce_eager=True)
    try:
        tok = llm.get_tokenizer()
        for k in sets:
            seqs = []
            for p in PROMPT_SETS[k]:  # one at a time: M=1, as scored
                ids = list(tok(p)["input_ids"])
                o = llm.generate([{"prompt_token_ids": ids}],
                                 SamplingParams(temperature=0, max_tokens=a.n))[0]
                seqs.append({"prompt": p, "start": len(ids),
                             "ids": ids + list(o.outputs[0].token_ids)})
            out = pathlib.Path(a.out) if a.out else pathlib.Path(a.out_dir) / f"set{k}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"set": k, "seqs_sha256": seqs_sha256(seqs), "seqs": seqs}))
            print(f"wrote {out}: set {k}, {len(seqs)} sequences")
    finally:
        _close(llm)


def cmd_score(a):
    if not (a.decode or a.prefill):
        raise SystemExit("pass --decode and/or --prefill")
    for kv in a.env or []:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    if a.seqs_dir:
        seq_sets = load_seq_sets(a.seqs_dir)
    else:
        seq_sets = {}
        for f in a.seqs or []:
            doc = json.loads(pathlib.Path(f).read_text())
            seq_sets[int(doc.get("set", _set_id(pathlib.Path(f))))] = doc["seqs"]
    if not seq_sets:
        raise SystemExit("pass --seqs-dir or --seqs")
    extra = json.loads(a.llm_kwargs) if a.llm_kwargs else {}
    extra.update(scoring_llm_kwargs(a.max_num_seqs))
    if a.mode == "eager":
        extra["enforce_eager"] = True
    llm = _llm(a, **extra)
    try:
        results = {k: score_seqs(llm, seqs, a.decode, a.prefill,
                                 one_at_a_time=a.max_num_seqs == 1)
                   for k, seqs in sorted(seq_sets.items())}
    finally:
        _close(llm)
    for k, res in results.items():
        res.update({"set": k, "name": a.name, "mode": a.mode, "env": a.env or [],
                    "llm_kwargs": {x: v for x, v in extra.items() if x != "logits_processors"},
                    "max_num_seqs": a.max_num_seqs})
        out = pathlib.Path(a.out_dir) / f"set{k}" / f"{a.name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res))
        msg = f"wrote {out}: {len(res['seqs'])} sequences"
        if a.decode:
            bad, n = top1_disagreements(res)
            msg += f", decode forced OK, raw top-1 != forced at {bad}/{n} steps"
        print(msg)


def cmd_greedy(a):
    """Free-running greedy on PROMPT_SETS[--set] (all prompts submitted at
    once, max_num_seqs as given), for T4b on either stack (does eager vs
    graph replay diverge there too?)."""
    from vllm import SamplingParams

    extra = json.loads(a.llm_kwargs) if a.llm_kwargs else {}
    extra["max_num_seqs"] = a.max_num_seqs
    if a.mode == "eager":
        extra["enforce_eager"] = True
    llm = _llm(a, **extra)
    try:
        prompts = PROMPT_SETS[a.set]
        outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=a.n))
        toks = [list(o.outputs[0].token_ids) for o in outs]
    finally:
        _close(llm)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"set": a.set, "mode": a.mode, "max_num_seqs": a.max_num_seqs,
                               "llm_kwargs": extra, "prompts": prompts, "tokens": toks}))
    print(f"wrote {out}: {len(toks)} prompts x {a.n} tokens")


def first_divergence(x: list[int], y: list[int]) -> int | None:
    return next((i for i, (p, q) in enumerate(zip(x, y)) if p != q),
                None if len(x) == len(y) else min(len(x), len(y)))


def cmd_compare_greedy(a):
    ga, gb = (json.loads(pathlib.Path(f).read_text()) for f in (a.a, a.b))
    same = 0
    for i, (x, y) in enumerate(zip(ga["tokens"], gb["tokens"])):
        d = first_divergence(x, y)
        same += d is None
        print(f"prompt {i}: " + ("identical" if d is None else f"differs at {d}"))
    print(f"identical {same}/{len(ga['tokens'])}")


def cmd_seqs_from_golden(a):
    """Golden greedy records (T5's FLINT_SM70_GOLDEN) -> a scorable seqs
    file, for forced decode of the golden continuation (T5 near-tie rule)."""
    seqs = golden_seqs(json.loads(pathlib.Path(a.golden).read_text()), a.match)
    if not seqs:
        raise SystemExit(f"no golden prompt contains {a.match!r}")
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"set": a.set, "seqs_sha256": seqs_sha256(seqs), "seqs": seqs}))
    print(f"wrote {out}: {len(seqs)} golden sequence(s) as set {a.set}")


def cmd_compare(a):
    s = stats(metric(json.load(open(a.a)), a.metric), metric(json.load(open(a.b)), a.metric))
    print(json.dumps(s))
    if a.out:
        json.dump(s, open(a.out, "w"))


def cmd_envelope(a):
    env = build_envelope(a.scores_dir, a.min_sets, a.pairs)
    pathlib.Path(a.out).write_text(json.dumps(env, indent=1))
    for pair in OPTIONAL_PAIRS:
        if not a.pairs and pair not in env["pairs"]:
            print(f"{pair}: skipped, no setK/{PAIRS[pair][1]}.json in {a.scores_dir} "
                  f"(its gate fails until they are scored)")
    for pair, by_metric in env["pairs"].items():
        for m, e in by_metric.items():
            for k, s in e["per_set"].items():
                print(f"{pair} {m} set{k}: mean={s['mean']:.4g} max={s['max']:.4g} "
                      f">{OVER}={s['over_0_1']}/{s['n']} >{OVER_1_0}={s['over_1_0']}")
            an = e["anchor"]
            print(f"{pair} {m} ANCHOR: mean={an['mean']:.4g} max={an['max']:.4g} "
                  f">{OVER}<={an['over_0_1']} >{OVER_1_0}<={an['over_1_0']}")
        if by_metric:
            ea = effective_anchor(env, pair, next(iter(by_metric)))
            print(f"{pair} GATE: max over {'+'.join(ea['max_over'])} = {ea['max']:.4g}, "
                  f">{OVER_1_0} anchor {ea['over_1_0']} -> "
                  f"{limits_text(ea).split(', ', 1)[1]}")
    print(f"-> {a.out}")


TUNE_SMALL_SHAPES_VARS = tuple(
    f"VLLM_SM70_{q}_TUNE_SMALL_SHAPES" for q in ("NVFP4", "FP8", "AWQ", "MXFP4")
)


def _deterministic_kernels() -> None:
    """Turn TurboMind's per-instance small-shape autotune off (both stacks use
    the same env names) unless M5_ALLOW_TUNING=1; print the setting. Must run
    before vllm/vllm_sm70 import (the extension reads it at load)."""
    if os.environ.get("M5_ALLOW_TUNING") != "1":
        for var in TUNE_SMALL_SHAPES_VARS:
            os.environ[var] = "0"
    problem = lut_strict_problem(os.environ)
    if problem:
        raise SystemExit(problem)
    print("tuning: " + " ".join(f"{v}={os.environ.get(v, '<unset>')}"
                                for v in TUNE_SMALL_SHAPES_VARS)
          + f" LUT: path={os.environ.get(LUT_PATH_ENV, '<unset>')} "
          f"strict={os.environ.get(LUT_STRICT_ENV, '<unset>')}", flush=True)


LUT_PATH_ENV = "VLLM_SM70_GEMM_LUT_PATH"
LUT_STRICT_ENV = "VLLM_SM70_GEMM_LUT_STRICT"


def lut_strict_problem(env) -> str | None:
    """Tuning on (M5_ALLOW_TUNING=1) with a persisted
    LUT must run in strict mode, so a stale or missing LUT fails instead of
    re-tuning per engine instance. None when the setting is acceptable."""
    if (env.get("M5_ALLOW_TUNING") == "1" and env.get(LUT_PATH_ENV)
            and env.get(LUT_STRICT_ENV) != "1"):
        return (f"M5_ALLOW_TUNING=1 with {LUT_PATH_ENV} set needs {LUT_STRICT_ENV}=1 "
                "(strict LUT)")
    return None


def main(argv=None):
    _deterministic_kernels()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "score"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--tp", type=int, default=2)
        p.add_argument("--hf-overrides", default=None)
        p.add_argument("--gpu-util", type=float, default=0.85)
    gp = sub.choices["gen"]
    gp.add_argument("--set", type=int, action="append", help="prompt set id, repeatable")
    gp.add_argument("--out-dir", help="writes OUT_DIR/setK.json")
    gp.add_argument("--out", help="single-set output file")
    gp.add_argument("--n", type=int, default=64)
    sp = sub.choices["score"]
    sp.add_argument("--seqs-dir", help="directory of setK.json from gen")
    sp.add_argument("--seqs", action="append", help="setK.json, repeatable")
    sp.add_argument("--out-dir", required=True, help="writes OUT_DIR/setK/NAME.json")
    sp.add_argument("--name", required=True, help="eager | graphs | unfused | ...")
    sp.add_argument("--mode", choices=["eager", "graphs"], required=True)
    sp.add_argument("--decode", action="store_true", help="forced-decode logprobs")
    sp.add_argument("--prefill", action="store_true", help="prompt_logprobs (prefill)")
    sp.add_argument("--max-num-seqs", type=int, default=1,
                    help="1 (default): one sequence at a time, M=1; N>1 batches them")
    sp.add_argument("--env", action="append", help="K=V, repeatable")
    sp.add_argument("--llm-kwargs", default=None, help="JSON merged into LLM(...)")
    cp = sub.add_parser("compare")
    cp.add_argument("a")
    cp.add_argument("b")
    cp.add_argument("--metric", choices=METRICS, default="decode")
    cp.add_argument("--out")
    ep = sub.add_parser("envelope")
    ep.add_argument("--scores-dir", required=True)
    ep.add_argument("--out", required=True)
    ep.add_argument("--min-sets", type=int, default=MIN_SETS)
    ep.add_argument("--pairs", action="append", choices=sorted(PAIRS),
                    help="restrict to these pairs (e.g. eager_vs_eager for our own noise)")
    gr = sub.add_parser("greedy")
    gr.add_argument("--model", required=True)
    gr.add_argument("--tp", type=int, default=2)
    gr.add_argument("--hf-overrides", default=None)
    gr.add_argument("--gpu-util", type=float, default=0.85)
    gr.add_argument("--mode", choices=["eager", "graphs"], required=True)
    gr.add_argument("--set", type=int, default=0)
    gr.add_argument("--n", type=int, default=256)
    gr.add_argument("--max-num-seqs", type=int, default=1)
    gr.add_argument("--llm-kwargs", default=None, help="JSON merged into LLM(...)")
    gr.add_argument("--out", required=True)
    cg = sub.add_parser("compare-greedy")
    cg.add_argument("a")
    cg.add_argument("b")
    sg = sub.add_parser("seqs-from-golden")
    sg.add_argument("--golden", required=True)
    sg.add_argument("--match", default=None, help="substring of the prompt")
    sg.add_argument("--set", type=int, default=9, help="set id to write")
    sg.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "gen" and not (a.out or a.out_dir):
        ap.error("gen needs --out-dir (or --out for one set)")
    {"gen": cmd_gen, "score": cmd_score, "compare": cmd_compare,
     "envelope": cmd_envelope, "greedy": cmd_greedy,
     "compare-greedy": cmd_compare_greedy,
     "seqs-from-golden": cmd_seqs_from_golden}[a.cmd](a)


if __name__ == "__main__":
    main()
