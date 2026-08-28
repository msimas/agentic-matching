"""Bounded agentic loop (N=3 rounds by default) for the linking stage.

Each round: train, score, have the LLM revise the attribute set, retrain. It stops
early once the proxy F1 against the calibration holdout stabilizes, or no further
revision is proposed. Each round's predictions summary, degeneracy flags, and holdout
evaluation are logged to <run_dir>/linking_round<N>.json for SME review. The full set
of predicted pairs, not just the JSON's top/bottom-N examples, is written to
<run_dir>/matches_round<N>.csv for direct inspection. <run_dir> is
data/artifacts/<block>/<run_id>/, see config.py's run_artifacts_dir/new_run_id.

<run_dir>/final_matches.csv has no round number: it is overwritten each round, so it
always reflects this run's latest state, the same pattern
attributes/generated/<block>/latest.json uses across runs. It is the actual
deliverable: one best FNDDS record per catalog/commercial-product record (see
evaluate.best_match_per_catalog), not every candidate pair.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agentic_matching.attributes.agent_loop import (
    _candidate_boolean_terms,
    _field_stats,
    _load_block,
    _pooled_values,
    _sample_pairs,
    load_latest_attributes,
)
from agentic_matching.attributes.metrics import check_correlations
from agentic_matching.attributes.revision import revise_attributes
from agentic_matching.attributes.rules import attribute_set_signature, filter_reintroduced_attributes
from agentic_matching.attributes.seed_rules import get_seed_attribute_notes
from agentic_matching.config import agent_loop_settings, new_run_id, round_temperature, run_artifacts_dir
from agentic_matching.linking import splink_model
from agentic_matching.linking.degeneracy_check import (
    check_degeneracy,
    degenerate_attribute_columns,
    export_trained_settings,
)
from agentic_matching.linking.evaluate import (
    attribute_discriminative_power,
    best_match_per_catalog,
    export_predictions_csv,
    holdout_error_examples,
    plausibility_report,
    score_against_holdout,
)
from agentic_matching.linking.nutrient_check import compute_nutrient_deviation
from agentic_matching.linking.nutrition_priors import apply_nutrition_priors
from agentic_matching.llm.client import ChatClient, get_llm_client

log = logging.getLogger(__name__)


@dataclass
class LinkingRound:
    round: int
    attributes: list[dict[str, Any]]
    degeneracy_flags: list[dict[str, Any]]
    holdout_evaluation: dict[str, Any]
    attribute_discriminative_power: list[dict[str, Any]]
    holdout_error_examples: dict[str, list[dict[str, Any]]]
    plausibility: dict[str, Any]
    # Raw candidate-pair count at threshold=0.0, before the 0.5 "confident match"
    # filter `plausibility` is computed from. outer_loop.diagnose_blocking_problem
    # uses this specifically, not plausibility["n_pairs"], because a low
    # confident-match count can be an attribute-quality problem the inner revision
    # loop already handles, while a low raw candidate count means the blocking rule
    # itself left the model with too little to work with, regardless of attributes.
    n_candidate_pairs: int
    n_final_matches: int
    rationale: str
    matches_csv: str
    final_matches_csv: str
    # Attribute names proactively dropped before this round's training, because their
    # own comparison was degenerate (collapsed/label_switching/untrained) in a prior
    # same-round attempt. See degenerate_attribute_columns and the retrain loop in
    # run_linking_agent. Empty for a round that never needed this. Kept on the record,
    # not just logged, so it is visible in the artifact JSON without grepping logs.
    dropped_attributes: list[str] = field(default_factory=list)
    # Independent nutrient-value cross-check on this round's final_matches -- see
    # nutrient_check.py's module docstring. {"available": False, "reason": ...} when
    # the active catalog source has no nutrient data configured/built; a real report
    # otherwise. v1 is reporting only: this does not affect select_best_round.
    nutrient_deviation: dict[str, Any] = field(default_factory=dict)


def _choose_attributes_to_drop(
    degenerate: list[str],
    attrs: list[dict[str, Any]],
    discriminative_power: list[dict[str, Any]],
) -> tuple[list[str], str | None]:
    """Return which of `degenerate`'s attribute names to actually drop, and, if
    triggered, the name of the one deliberately spared.

    Returns (to_drop, kept_name). kept_name is None on the normal path, where some but
    not all of `attrs` are flagged, so all flagged ones are dropped.

    Guards against emptying `attrs` to zero in one pass. If every remaining attribute
    got flagged degenerate together, dropping all of them would hand the next retrain
    zero comparisons, which splink_model.build_comparisons correctly refuses with a
    ValueError. See the call site in run_linking_agent for the verified case:
    breaded_vegetables, where two categorical attributes both got flagged
    label_switching at once from EM-blocking-pool instability on a tiny block, neither
    actually bad on its own. When this happens, keep whichever flagged attribute has
    the best true/decoy discriminative-power gap
    (agreement_rate_true_pairs - agreement_rate_decoy_pairs) instead. That attribute
    also gets to retrain via splink_model.train's safer single-attribute path, a plain
    search-text-prefix EM block, not self-blocked."""
    if not degenerate or len(degenerate) < len(attrs):
        return degenerate, None
    power_by_name = {
        d["attribute"]: d.get("agreement_rate_true_pairs", 0.0) - d.get("agreement_rate_decoy_pairs", 0.0)
        for d in discriminative_power
    }
    keep = max(degenerate, key=lambda n: power_by_name.get(n, -1.0))
    return [n for n in degenerate if n != keep], keep


def _stabilized(prev_f1: float | None, cur_f1: float | None) -> bool:
    if prev_f1 is None or cur_f1 is None:
        return False
    return abs(prev_f1 - cur_f1) < agent_loop_settings.stabilization_delta


def _derived_evaluation_signals(
    cur_f1: float | None, max_achievable_f1: float | None, best_round_f1: float | None
) -> dict[str, Any]:
    """Precompute two arithmetic judgments as plain values, instead of leaving the LLM
    to compare raw numbers itself: "is f1 closing the gap toward max_achievable_f1"
    and "am I below best_round_so_far". Correct division and subtraction is not what
    an LLM call should spend its reasoning budget on; the actual judgment, what to do
    about a low percentage or a regression, still belongs to it.

    "f1_pct_of_ceiling": cur_f1 as a percentage of max_achievable_f1 (0-100, rounded
    to the nearest integer; percentage points are legible without decimals here).
    Omitted when either input is missing, or when max_achievable_f1 is 0. A holdout
    sample with zero resolvable true catalog items (see _resolvable_ceiling) makes any
    percentage meaningless, not just a division to dodge.

    "regressed_from_best_round": {"f1_delta": cur_f1 - best_round_f1}, always <= 0
    when present, since the caller only supplies best_round_f1 when the current round
    is not already the best one (see run_linking_agent's best_round_so_far). Omitted
    when best_round_f1 is not given."""
    signals: dict[str, Any] = {}
    if cur_f1 is not None and max_achievable_f1:
        signals["f1_pct_of_ceiling"] = round(cur_f1 / max_achievable_f1 * 100)
    if cur_f1 is not None and best_round_f1 is not None:
        signals["regressed_from_best_round"] = {"f1_delta": round(cur_f1 - best_round_f1, 4)}
    return signals


def select_best_round(rounds: list[LinkingRound]) -> LinkingRound:
    """Pick which round's results are the actual final deliverable.

    Not just the last round: a later revision can regress. Verified case (yogurt
    block): round 3 reached holdout f1=0.048 with 55,516 real confident matches;
    round 4's revision collapsed real-world matching to zero confident matches, out
    of 296K candidates, while its holdout f1 (0.024) merely looked "back to round 0's
    baseline", not obviously catastrophic. The calibration-holdout f1 metric alone
    does not reliably catch this class of regression; only `plausibility` (the actual
    target-domain prediction count) does. This function is public, not
    `_`-prefixed, because outer_loop.py needs the exact same selection, not a
    re-implementation of it, to keep what it reports consistent with what
    run_linking_agent leaves on disk as the deliverable.

    Scored as (not collapsed, no degeneracy flags, holdout f1), in that priority
    order. A round with zero confident real-world matches is disqualified outright,
    regardless of how good its calibration-proxy f1 looks. Among rounds that are not
    collapsed, prefer no degeneracy flags, then the highest f1.
    """

    def _score(r: LinkingRound) -> tuple[bool, bool, float]:
        collapsed = r.plausibility.get("n_pairs", 0) == 0
        f1 = r.holdout_evaluation.get("f1") or 0.0
        return (not collapsed, not r.degeneracy_flags, f1)

    return max(rounds, key=_score)


def _train_and_evaluate_round(
    block_name: str, round_idx: int, attrs: list[dict[str, Any]], run_dir: Path
) -> tuple[LinkingRound, list[dict[str, Any]], Any, Any]:
    """Train and evaluate one round with the given attribute set, writing this
    round's matches CSV and final_matches CSV as a side effect.

    Returns the round record, the attribute set actually used (build_linker may drop
    attributes that turned out unobservable on one side -- see
    splink_model._drop_unobservable_attrs), and the prepared fndds/off frames, needed
    by the caller's correlation check when building the next round's revision prompt.

    Called more than once for the same `round_idx` when run_linking_agent's retrain
    loop (see its docstring) proactively drops a degenerate attribute. Each call
    fully overwrites that round's matches/final_matches CSVs with the latest retrain,
    so what is on disk always reflects the attribute set actually kept, never a stale
    attempt that included an attribute since dropped.
    """
    log.info("=== linking round %d for block '%s': training ===", round_idx, block_name)
    # build_linker may drop attributes that turned out unobservable on one side.
    # Reassign `attrs` to what it actually returns, so every downstream use this
    # round (train, holdout scoring, CSV export, the artifact, next round's LLM
    # prompt) stays consistent with what the trained linker's settings contain.
    linker, fndds_df, catalog_df, attrs = splink_model.build_linker(block_name, attrs)
    # Concise, always-INFO summary of what this round is actually training with,
    # distinct from the full prompt/response dump at DEBUG (see llm/client.py) and
    # from _write_artifact's full-fidelity JSON below. This is the one line to scan
    # when skimming a run's log to see how the attribute set evolved round over
    # round, without opening every artifact file. Reflects what build_linker
    # actually kept, not just what was proposed.
    log.info(
        "block '%s' round %d selected linking attributes: %s",
        block_name,
        round_idx,
        [f"{a['name']} ({a['kind']})" for a in attrs],
    )
    splink_model.train(linker, attrs)

    raw_trained_settings = export_trained_settings(linker)
    # Pure value-agreement comparison against the same calibration holdout, not a
    # model prediction. Cheap enough to compute every round regardless of block size
    # (see its docstring for why this is a different, complementary signal to both
    # holdout_eval's aggregate f1 and correlation_flags below). Computed here, before
    # the nutrition-prior blend below, because apply_nutrition_priors needs each
    # attribute's n_true_pairs to weight how much its EM estimate vs. the domain
    # prior gets trusted -- see nutrition_priors.py's docstring.
    discriminative_power = attribute_discriminative_power(block_name, attrs)
    # A nutrition-significant attribute (meat/dairy/egg/sugar/molasses -- see
    # nutrition_priors.py) has its EM-trained m/u blended toward a domain prior
    # rather than trusted as-is. Every other comparison passes through unchanged;
    # there is no longer a `description` comparison to separately damp (see
    # splink_model.build_comparisons' docstring for why it was removed entirely
    # rather than kept-but-suppressed). This produces a new settings dict each step,
    # so rebuild the linker from the final one, so every downstream prediction and
    # degeneracy check reflects the actual, adjusted weights, not EM's raw estimate.
    trained_settings = apply_nutrition_priors(raw_trained_settings, attrs, discriminative_power)
    if trained_settings != raw_trained_settings:
        linker = splink_model.linker_from_settings(fndds_df, catalog_df, trained_settings)

    degeneracy_flags = check_degeneracy(trained_settings)

    predictions = splink_model.predict(linker, threshold=0.5)
    plausibility = plausibility_report(predictions)
    holdout_eval = score_against_holdout(block_name, attrs, trained_settings)
    # Concrete wrong pairs, not just aggregate numbers -- see its docstring for why
    # this lets the revision LLM (below) reason about what new attribute would fix a
    # real mistake, not just which existing ones are weak.
    error_examples = holdout_error_examples(block_name, attrs, trained_settings)

    # Exported separately from `predictions`, not gated on the 0.5 "confident match"
    # threshold above. The CSV is a review artifact, not a decision, so it should
    # always show the best available candidates; confidence is conveyed by the
    # match_probability column itself, not a hard cutoff. Otherwise a weak
    # block/attribute combination can produce an empty, unhelpful file even when
    # real, unconfident candidates exist. Verified case: yogurt's threshold=0.5
    # predictions were empty despite 304K real candidate pairs, topping out at
    # match_probability 0.21. export_predictions_csv's own `top_n` cap (default
    # 5000) keeps the file a manageable size regardless.
    all_predictions = splink_model.predict(linker, threshold=0.0)
    run_dir.mkdir(parents=True, exist_ok=True)
    matches_csv_path = run_dir / f"matches_round{round_idx}.csv"
    n_written = export_predictions_csv(all_predictions, attrs, matches_csv_path)
    log.info(
        "Wrote %s (top %d of %d candidate pairs by match_probability)",
        matches_csv_path,
        n_written,
        len(all_predictions),
    )

    # The actual deliverable (see this module's docstring): one best FNDDS record
    # per catalog/commercial-product record, not every candidate. No round number: it
    # always reflects this latest round, so a downstream consumer always reads the
    # current best output without needing to know which round number "won".
    final_matches = best_match_per_catalog(all_predictions)
    final_matches_csv_path = run_dir / "final_matches.csv"
    n_final_written = export_predictions_csv(final_matches, attrs, final_matches_csv_path, top_n=None)
    log.info(
        "Wrote %s (%d catalog records, each with its single best FNDDS match)",
        final_matches_csv_path,
        n_final_written,
    )

    # Independent of every other signal above (see nutrient_check.py's module
    # docstring): scores final_matches itself, since that's what actually ships, not
    # the full candidate pool. Cheap relative to training/prediction, so run every
    # round unconditionally; gracefully reports {"available": False} rather than
    # raising when the active catalog source has no nutrient data configured.
    nutrient_deviation = compute_nutrient_deviation(final_matches)

    rationale = f"round {round_idx} trained with {len(attrs)} attributes"
    round_obj = LinkingRound(
        round=round_idx,
        attributes=attrs,
        degeneracy_flags=degeneracy_flags,
        holdout_evaluation=holdout_eval,
        attribute_discriminative_power=discriminative_power,
        holdout_error_examples=error_examples,
        plausibility=plausibility,
        n_candidate_pairs=len(all_predictions),
        n_final_matches=n_final_written,
        rationale=rationale,
        nutrient_deviation=nutrient_deviation,
        matches_csv=str(matches_csv_path),
        final_matches_csv=str(final_matches_csv_path),
    )
    return round_obj, attrs, fndds_df, catalog_df


def run_linking_agent(
    block_name: str, client: ChatClient | None = None, run_dir: Path | None = None
) -> list[LinkingRound]:
    """`run_dir` is where this run's artifacts (linking_round<N>.json,
    matches_round<N>.csv, final_matches.csv) are written: data/artifacts/
    <block_name>/<run_id>/. Defaults to a fresh one (own new_run_id()) for a
    standalone call (e.g. scripts/07_run_splink_and_evaluate.py). outer_loop.py
    passes the same run_dir it uses for blocking/attributes too, so one
    outer-loop invocation's artifacts all land in one run folder together."""
    run_dir = run_dir or run_artifacts_dir(block_name, new_run_id())
    client = client or get_llm_client()
    attrs = load_latest_attributes(block_name)

    # Grounding for this loop's attribute-revision calls (below). The block does not
    # change across rounds, so this is computed once, from the raw materialized block
    # (data/blocks/<block>_{fndds,off}.parquet), not from splink_model.build_linker's
    # prepared frames: those carry only unique_id/description/search_text/attribute
    # columns, not the raw category/brand fields _field_stats needs. Uses the same
    # functions and block-scoped data as the standalone attribute agent loop -- see
    # attributes/agent_loop.py::run_attribute_agent for the identical pattern.
    raw_fndds_df, raw_catalog_df = _load_block(block_name)
    sample_pairs = _sample_pairs(raw_fndds_df, raw_catalog_df)
    field_stats = _field_stats(raw_fndds_df, raw_catalog_df)
    candidate_terms = _candidate_boolean_terms(raw_fndds_df, raw_catalog_df, block_name)

    rounds: list[LinkingRound] = []
    prev_f1: float | None = None
    # Names dropped by the retrain-on-collapse loop below, across all rounds so far.
    # Echoed to the revision LLM (via the evaluation payload) so it does not propose
    # the same non-discriminating attribute back, and also used to filter its
    # response defensively in case it does anyway.
    auto_dropped: list[str] = []
    # Thrashing detection: auto_dropped (above) only catches exact name reuse, but
    # the LLM can retry the same underlying idea under a different attribute name
    # every time. Each definition call invents its own snake_case name for a gap
    # concept (see revision.py's define_attributes), so a rejected concept has no
    # name to be recognized by the next round. Verified case (beans block): a
    # "preparation method" gap concept was proposed 3 times across rounds 3-5 (as
    # beans_preparation, then twice more), auto-dropped every time for zero
    # discriminating power, burning 2 of a 6-round budget on an idea already
    # disproven on its first attempt. Maps normalized gap_concept to every attribute
    # name tried for it this run, so we can tell "tried, dropped, tried again" apart
    # from "tried once."
    concept_attempts: dict[str, list[str]] = {}
    # Full attribute definitions ever seen this run, keyed by name. Lets
    # concept_history (below) show the LLM exactly what keyword shape it already
    # tried for a concept, not just that something with that name failed. Seeded
    # with the starting attributes so redefining one of those is also traceable.
    attempted_definitions: dict[str, dict[str, Any]] = {a["name"]: a for a in attrs}
    # Why each auto-dropped attribute failed (degenerate_attribute_columns' `kind`),
    # keyed by name. Paired with concept_attempts/attempted_definitions to build
    # concept_history for the next revision call (see revision.py's identify_gap/
    # define_attributes docstrings for why this is structured payload, not just a
    # guidance string: a prose thrashing note alone did not stop "preparation
    # method" from being re-identified across 3 rounds in the run that motivated
    # this).
    drop_reasons: dict[str, str] = {}
    # The exact definition each auto-dropped attribute had at the moment it was
    # dropped, keyed by name. Captured here rather than reused from
    # attempted_definitions, because that dict gets overwritten with each round's
    # latest proposal, while this needs to stay frozen at drop time for the
    # reintroduced-name guard below to compare against.
    dropped_definitions: dict[str, dict[str, Any]] = {}

    for round_idx in range(agent_loop_settings.max_rounds):
        try:
            round_result, attrs, fndds_df, catalog_df = _train_and_evaluate_round(block_name, round_idx, attrs, run_dir)
            # Proactively drop any attribute whose own comparison is degenerate
            # (collapsed/label_switching/untrained -- see degenerate_attribute_columns's
            # docstring for why all three mean "no usable signal" for an attribute
            # comparison) in this round's trained model, then retrain the same round
            # without it, rather than only handing it to the LLM as feedback and
            # hoping a future revision notices. Real cases this fixes on the beans
            # block: `beans_is_bean_dip` stayed collapsed through 6 rounds of
            # attribute revision, and `beans_preparation_method` showed
            # label_switching in every round of the block's history (true pairs
            # agreed on it 0% of the time vs 0.2% for random decoy pairs -- see
            # attribute_discriminative_power). In both cases the LLM kept revising
            # other attributes instead of dropping the broken one, and the outer
            # loop then misdiagnosed the survivor as a blocking problem. Looped, not
            # a single pass, since dropping one attribute can occasionally unmask
            # another; bounded naturally because `attrs` strictly shrinks each pass.
            dropped_this_round: list[str] = []
            while attrs:
                degenerate = degenerate_attribute_columns(round_result.degeneracy_flags, {a["name"] for a in attrs})
                if not degenerate:
                    break
                kinds_by_name = {
                    f["column"]: f["kind"] for f in round_result.degeneracy_flags if f.get("column") in degenerate
                }
                degenerate, kept_name = _choose_attributes_to_drop(
                    degenerate, attrs, round_result.attribute_discriminative_power
                )
                if kept_name:
                    log.warning(
                        "block '%s' round %d: every remaining attribute was flagged degenerate at "
                        "once -- keeping %r (best true/decoy discriminative gap among them) instead "
                        "of dropping down to zero comparisons (see _choose_attributes_to_drop's "
                        "docstring for why).",
                        block_name, round_idx, kept_name,
                    )
                    kinds_by_name = {k: v for k, v in kinds_by_name.items() if k != kept_name}
                    if not degenerate:
                        break
                log.warning(
                    "block '%s' round %d: proactively dropping attribute(s) %s -- "
                    "degeneracy flag(s) %s in this round's own trained model (see "
                    "degenerate_attribute_columns's docstring for what each flag kind "
                    "means for an attribute comparison); retraining round %d without them "
                    "instead of waiting on attribute revision to notice.",
                    block_name,
                    round_idx,
                    degenerate,
                    kinds_by_name,
                    round_idx,
                )
                drop_reasons.update(kinds_by_name)
                dropped_definitions.update({a["name"]: a for a in attrs if a["name"] in degenerate})
                dropped_this_round.extend(degenerate)
                attrs = [a for a in attrs if a["name"] not in degenerate]
                round_result, attrs, fndds_df, catalog_df = _train_and_evaluate_round(block_name, round_idx, attrs, run_dir)
        except Exception:
            # Training itself can fail, not just the LLM revision call below. See
            # splink_model.build_comparisons' docstring for the verified case: a
            # weak local model proposed and kept attributes that all ended up
            # unobservable and got dropped, leaving zero comparisons for splink to
            # train. This used to be masked by `description` always being a
            # fallback comparison; now it raises a clear ValueError instead of a
            # cryptic splink-internals SQL crash, but still needs to be caught here
            # rather than take down the whole run.
            log.exception(
                "Training failed for block '%s' round %d; stopping here.", block_name, round_idx
            )
            if not rounds:
                # Round 0 itself never produced a usable model. There is no prior
                # round's attributes to fall back to, unlike the revision-call
                # failure below, which always has at least round 0 already
                # recorded, so there is nothing left to report. This matches what
                # callers (e.g. outer_loop.diagnose_blocking_problem,
                # select_best_round) already expect from a linking loop that
                # produced no rounds: both handle an empty list, not just a
                # nonempty one with a bad last entry.
                log.error(
                    "block '%s': linking produced zero usable rounds -- the starting "
                    "attribute set has no comparisons splink can train on. Nothing to "
                    "report; fix the block's attributes before retrying.",
                    block_name,
                )
                client.log_usage_summary(label=f"{block_name} linking, cumulative")
                return []
            break
        if dropped_this_round:
            round_result.dropped_attributes = dropped_this_round
            auto_dropped.extend(dropped_this_round)

        rounds.append(round_result)
        _write_artifact(run_dir, rounds[-1])

        degeneracy_flags = round_result.degeneracy_flags
        holdout_eval = round_result.holdout_evaluation
        discriminative_power = round_result.attribute_discriminative_power
        error_examples = round_result.holdout_error_examples
        cur_f1 = holdout_eval.get("f1")
        log.info(
            "block=%s round=%d degeneracy_flags=%d holdout_precision=%s holdout_recall=%s holdout_f1=%s "
            "(category_precision=%s category_recall=%s category_f1=%s -- see score_against_holdout's "
            "docstring for why exact-UPC and category-level numbers can diverge this much) "
            "(max_achievable_f1=%s given %s resolvable / %s ambiguous true catalog items in this sample -- "
            "see _resolvable_ceiling's docstring for what caps this below 1.0)",
            block_name,
            round_idx,
            len(degeneracy_flags),
            holdout_eval.get("precision"),
            holdout_eval.get("recall"),
            cur_f1,
            holdout_eval.get("category_precision"),
            holdout_eval.get("category_recall"),
            holdout_eval.get("category_f1"),
            holdout_eval.get("max_achievable_f1"),
            holdout_eval.get("n_resolvable"),
            holdout_eval.get("n_ambiguous"),
        )

        if round_idx == agent_loop_settings.max_rounds - 1:
            break
        if not degeneracy_flags and _stabilized(prev_f1, cur_f1):
            log.info("Linking loop for '%s' stabilized after round %d", block_name, round_idx)
            break

        # Ask the LLM to revise the attribute set given this round's evaluation and a
        # fresh correlation check, same as the standalone attribute agent loop.
        # Includes the same block-grounded sample_pairs/field_stats/candidate_terms
        # (computed once, above), not just correlation/evaluation numbers in
        # isolation. Decomposed into keep/drop -> gap-identification -> definition
        # (see attributes/revision.py), rather than one big "revise everything"
        # call. degeneracy_flags is deliberately excluded from what is shown here: a
        # degenerate attribute-column flag is auto-remediated above (proactive drop,
        # before this point), not something the LLM needs to review or act on.
        values_df = _pooled_values(attrs, fndds_df.rename(columns={"search_text": "fndds_search_text"}), catalog_df)
        correlation_flags = check_correlations(values_df)
        evaluation: dict[str, Any] = {**holdout_eval, "attribute_discriminative_power": discriminative_power}
        # Only included when there's real data behind it (see nutrient_check.py's
        # module docstring) -- a run without nutrient data built sees no new prompt
        # content at all, not a payload full of nulls. Only the aggregate numbers, not
        # high_deviation_examples: those are for artifact-JSON/SME review, not sized
        # for a prompt payload the way holdout_error_examples' curated few are.
        if round_result.nutrient_deviation.get("available") and round_result.nutrient_deviation.get("mean_deviation") is not None:
            evaluation["nutrient_deviation"] = {
                "mean_deviation": round_result.nutrient_deviation["mean_deviation"],
                "pct_high_deviation": round_result.nutrient_deviation["pct_high_deviation"],
            }
        # best_round_so_far reuses select_best_round: the same (not collapsed, no
        # degeneracy, f1) priority the end of this loop uses to pick the actual
        # deliverable (see its docstring). This gives the revision call that same
        # trajectory awareness during the loop, not only after it is over. Verified
        # gap this closes (beans block): round 2 was this run's best (f1=0.065);
        # rounds 3-5 kept revising forward with strictly worse f1 each time, with
        # nothing telling the LLM it had drifted past its own best result, until the
        # outer regression-revert discarded 3 rounds' worth of exploration after the
        # fact. Only worth mentioning when it is not the round currently being
        # evaluated: there is no signal in "the best round so far is this one."
        best_so_far = select_best_round(rounds)
        best_round_f1 = None
        if best_so_far.round != round_idx:
            best_round_f1 = best_so_far.holdout_evaluation.get("f1")
            evaluation["best_round_so_far"] = {
                "round": best_so_far.round,
                "f1": best_round_f1,
                "category_f1": best_so_far.holdout_evaluation.get("category_f1"),
                "attribute_names": [a["name"] for a in best_so_far.attributes],
            }
        evaluation.update(_derived_evaluation_signals(cur_f1, holdout_eval.get("max_achievable_f1"), best_round_f1))
        guidance = get_seed_attribute_notes(block_name)
        if auto_dropped:
            note = (
                "Do not propose these already-tried, proactively-removed attributes "
                "again with the same definition -- their comparison showed zero "
                f"discriminating power in a trained model: {auto_dropped}."
            )
            guidance = f"{guidance}\n\n{note}" if guidance else note
        thrashing = {
            concept: names for concept, names in concept_attempts.items() if sum(n in auto_dropped for n in names) >= 2
        }
        if thrashing:
            tried = "; ".join(f"{concept!r} (tried as {names})" for concept, names in thrashing.items())
            note = (
                "You have repeatedly proposed a new attribute for the same underlying "
                "concept, each time under a different name, and every one of them was "
                f"auto-dropped for zero discriminating power once trained: {tried}. This "
                "is not a naming problem -- do not propose this concept again in any "
                "keyword-based form this run; if it matters, it needs a fundamentally "
                "different signal, not another rename of the same keywords."
            )
            guidance = f"{guidance}\n\n{note}" if guidance else note
        # Structured version of the same "already tried this" information above --
        # see revision.py's identify_gap/define_attributes docstrings. Only includes
        # concepts with at least one attempt that actually got auto-dropped. A
        # concept still under evaluation, not yet proven to fail, has nothing to
        # report here.
        concept_history: dict[str, list[dict[str, Any]]] = {}
        for concept, names in concept_attempts.items():
            entries = [
                {
                    "name": name,
                    "definition": {
                        k: v for k, v in attempted_definitions.get(name, {}).items() if k in ("fndds_keywords", "catalog_keywords", "categories")
                    },
                    "dropped_reason": drop_reasons[name],
                }
                for name in names
                if name in drop_reasons
            ]
            if entries:
                concept_history[concept] = entries
        # has_prior_state=True unconditionally. Unlike blocking/attributes' round 0,
        # this loop never lacks prior state: it always starts from an
        # already-persisted attribute set (see load_latest_attributes above), so
        # every round here has real evidence and an existing set to stay faithful
        # to, never a from-scratch "exploration" call.
        temperature = round_temperature(round_idx, has_prior_state=True)
        log.info(
            "Linking and revising matching attributes for block '%s' round %d: asking the LLM to revise matching attributes based "
            "on this round's linking results (temperature=%.2f).",
            block_name,
            round_idx,
            temperature,
        )
        try:
            new_attrs, revision_rationale, gap_concept = revise_attributes(
                client,
                block_name,
                attrs,
                correlation_flags=correlation_flags or None,
                evaluation=evaluation,
                error_examples=error_examples,
                sample_pairs=sample_pairs,
                field_stats=field_stats,
                candidate_terms=candidate_terms,
                guidance=guidance,
                fndds_texts=raw_fndds_df["description"].tolist(),
                catalog_texts=raw_catalog_df["search_text"].tolist(),
                temperature=temperature,
                concept_history=concept_history or None,
            )
            log.info("block '%s' round %d: %s", block_name, round_idx, revision_rationale)
            for a in new_attrs:
                attempted_definitions[a["name"]] = a
            if gap_concept:
                # Any name in new_attrs that did not already exist in attrs came
                # from this gap concept. A redefine or keep cannot introduce a new
                # name -- see define_attributes. Record these names against the
                # concept, so a later round can recognize "same idea, new name" (see
                # concept_attempts above).
                new_from_gap = [a["name"] for a in new_attrs if a["name"] not in {x["name"] for x in attrs}]
                if new_from_gap:
                    concept_attempts.setdefault(gap_concept.strip().lower(), []).extend(new_from_gap)
        except Exception:
            # See blocking/agent_loop.py's identical handling for why: this round's
            # own training/evaluation already succeeded and is already appended to
            # `rounds`. Only the next round's revision is lost, so stop here rather
            # than losing everything to an uncaught exception.
            log.exception(
                "Attribute-revision call failed after round %d for block '%s'; "
                "stopping here with the rounds completed so far.",
                round_idx,
                block_name,
            )
            break
        if auto_dropped:
            # See filter_reintroduced_attributes' docstring for the verified
            # regression a name-only version of this guard caused.
            new_attrs, same_as_before, reintroduced_new_definition = filter_reintroduced_attributes(
                new_attrs, auto_dropped, dropped_definitions
            )
            if same_as_before:
                log.warning(
                    "block '%s' round %d: LLM re-proposed already-dropped attribute(s) "
                    "%s with the SAME definition that already failed; filtering them "
                    "out again.",
                    block_name,
                    round_idx,
                    same_as_before,
                )
            if reintroduced_new_definition:
                log.info(
                    "block '%s' round %d: LLM re-proposed previously-dropped "
                    "attribute(s) %s under the same name but with a DIFFERENT "
                    "definition -- letting it retrain and be judged fresh instead of "
                    "blocking it purely by name.",
                    block_name,
                    round_idx,
                    reintroduced_new_definition,
                )
        if attribute_set_signature(new_attrs) == attribute_set_signature(attrs):
            log.info("LLM proposed no attribute changes for '%s'; stopping.", block_name)
            attrs = new_attrs
            break
        attrs = new_attrs
        prev_f1 = cur_f1

    if not rounds:
        # Defensive backstop, not the primary guard. The per-round try/except above
        # already returns early on a round-0 training failure, the only realistic
        # way to reach here with an empty list. Cheap insurance against
        # select_best_round's max() crashing on an empty sequence if some future
        # code path ever leaves `rounds` empty a different way.
        client.log_usage_summary(label=f"{block_name} linking, cumulative")
        return []

    # If the round the loop actually ended on is not the best one produced (see
    # select_best_round's docstring for the verified regression case), the "always
    # reflects the latest run" final_matches_<block>.csv would otherwise silently
    # ship a worse result than what this run already found. Retraining costs nothing
    # LLM-related, since splink training/prediction on these block sizes takes
    # seconds, not minutes, so this is cheap insurance, run regardless of how many
    # rounds happened.
    best = select_best_round(rounds)
    if best.round != rounds[-1].round:
        log.warning(
            "block '%s': round %d regressed (plausibility n_pairs=%s, holdout f1=%s) "
            "relative to round %d (n_pairs=%s, f1=%s) -- restoring round %d's "
            "attributes as the final deliverable instead of leaving the regressed "
            "round's results in final_matches.csv.",
            block_name,
            rounds[-1].round,
            rounds[-1].plausibility.get("n_pairs"),
            rounds[-1].holdout_evaluation.get("f1"),
            best.round,
            best.plausibility.get("n_pairs"),
            best.holdout_evaluation.get("f1"),
            best.round,
        )
        linker, _fndds_df, _catalog_df, _attrs = splink_model.build_linker(block_name, best.attributes)
        splink_model.train(linker, best.attributes)
        best_predictions = splink_model.predict(linker, threshold=0.0)
        final_matches = best_match_per_catalog(best_predictions)
        final_matches_csv_path = run_dir / "final_matches.csv"
        n_final_written = export_predictions_csv(final_matches, best.attributes, final_matches_csv_path, top_n=None)
        log.info(
            "Restored %s from round %d (%d catalog records, each with its single best FNDDS match)",
            final_matches_csv_path,
            best.round,
            n_final_written,
        )

    client.log_usage_summary(label=f"{block_name} linking, cumulative")
    return rounds


def _write_artifact(run_dir: Path, r: LinkingRound) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"linking_round{r.round}.json"
    payload = asdict(r)
    path.write_text(json.dumps(payload, indent=2, default=str))
    log.info("Wrote %s", path)
