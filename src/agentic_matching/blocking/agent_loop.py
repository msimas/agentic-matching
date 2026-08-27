"""Bounded agentic loop (N=3 rounds by default) that builds a blocking rule.

The LLM proposes a rule. The rule is scored against the calibration proxy
(pair completeness, reduction ratio) and block-size diagnostics. The LLM then
revises the rule. The loop stops early if the metrics stabilize. Each round's
rule and metrics are written to data/artifacts/ for SME review. The final
round also materializes the FNDDS/catalog block subsets used downstream.

`run_blocking_agent`'s optional `linking_feedback` parameter lets
outer_loop.py feed a finding from a later stage back into this one. The
finding comes from a full run through attribute generation and linking (see
outer_loop.diagnose_blocking_problem) and specifically implicates the
blocking rule, not just the attributes. It is echoed to the LLM every round,
the same way `notes` is. A plain call with no outer loop leaves it None.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb

from agentic_matching import profiling
from agentic_matching.blocking.metrics import evaluate_rule
from agentic_matching.blocking.revision import revise_rule
from agentic_matching.blocking.rules import fndds_predicate_sql, catalog_predicate_sql
from agentic_matching.blocking.seed_rules import get_seed_notes, get_seed_rule
from agentic_matching.config import (
    BLOCKS_DIR,
    FDC_DUCKDB_PATH,
    OFF_PARQUET,
    OFF_SEARCH_TEXT_PARQUET,
    agent_loop_settings,
    new_run_id,
    round_temperature,
    run_artifacts_dir,
)
from agentic_matching.llm.client import ChatClient, get_llm_client
from agentic_matching.llm.prompts import build_blocking_prompt

log = logging.getLogger(__name__)


@dataclass
class BlockingRound:
    round: int
    rule: dict[str, Any]
    metrics: dict[str, Any]
    rationale: str


def _sample_texts(con: duckdb.DuckDBPyConnection, block_name: str, n: int = 40) -> tuple[list[str], list[str]]:
    """Build seed samples for round 0.

    Return records that already plausibly mention the block's canonical
    term, so the LLM has real in-block examples to mine keywords from."""
    from agentic_matching.blocking.metrics import term_predicate_sql

    # ORDER BY makes the sample, and any keywords mined from it, reproducible
    # across runs. LIMIT alone leaves row order up to DuckDB's query plan.
    # That plan was observed to change which keywords got proposed and swing
    # block size by 2-3x between two runs of otherwise identical code.
    fndds_pred = term_predicate_sql("lower(description)", block_name)
    fndds_rows = con.execute(
        f"SELECT description FROM v_fndds WHERE {fndds_pred} ORDER BY fdc_id LIMIT {n}"
    ).fetchall()
    catalog_path = str(OFF_SEARCH_TEXT_PARQUET).replace("'", "''")
    catalog_pred = term_predicate_sql("lower(coalesce(product_name, ''))", block_name)
    catalog_rows = con.execute(
        f"""
        SELECT product_name FROM read_parquet('{catalog_path}')
        WHERE {catalog_pred} ORDER BY code LIMIT {n}
        """
    ).fetchall()
    return [r[0] for r in fndds_rows if r[0]], [r[0] for r in catalog_rows if r[0]]


def _category_options(
    con: duckdb.DuckDBPyConnection, block_name: str, k: int = 25, min_specificity: float = 0.2
) -> dict[str, list[dict[str, Any]]]:
    """List real category values seen among records already plausibly in this
    block, with their counts. Uses the same seed-term-filtered population as
    `_sample_texts`.

    This lets the LLM (or mock.py) propose a structured category-membership
    predicate (see rules.py) instead of relying only on free-text keywords.
    A structured predicate is far more precise when a clean matching category
    exists, e.g. FNDDS's WWEIA "Yogurt, regular" / "Yogurt, Greek" categories,
    or the catalog's "en:yogurts" tag.

    `k` was 15, then raised to 25 after keywords and categories became AND'd
    instead of OR'd (see rules.py's module docstring). A low-volume but
    specific category can matter more now: missing it drops every record
    tagged with only that category, not just one match path among several.
    A real case was cut off by the old limit: for 'beans',
    `en:cannellini-beans` (specificity 0.7, above min_specificity) ranked
    16th by within-block count and was invisible to the LLM at k=15.

    Filters out categories below `min_specificity`: the fraction of the
    category's entire catalog-wide membership that also plausibly belongs to
    this block (matches the seed term). A broad umbrella category, e.g.
    the catalog's "en:dairies" (which also covers cheese, milk, butter, cream), can
    have a large count within the term-filtered sample without being
    block-specific, simply because its catalog-wide membership is huge. Raw
    count alone cannot tell a genuinely block-specific category apart from a
    broad one that happens to have some relevant members. Verified case
    (LLM_DEVICE=ollama, yogurt block): "en:dairies" (175,806 catalog-wide
    members, specificity 0.097) inflated the catalog block to 194,722 records,
    80% false positives. This happened alongside "en:yogurts" (36,121
    members, specificity 0.449) and "en:greek-style-yogurts" (4,107 members,
    specificity 0.655), both well clear of the 0.2 cutoff — so this filter is
    not just "reject big categories."
    """
    from agentic_matching.blocking.metrics import term_predicate_sql

    fndds_term_pred = term_predicate_sql("lower(description)", block_name)
    fndds_rows = con.execute(
        f"""
        WITH term_matched AS (
            SELECT wweia_food_category_description AS cat, count(*) AS matched
            FROM v_fndds
            WHERE {fndds_term_pred} AND wweia_food_category_description IS NOT NULL
            GROUP BY 1
        ),
        catalog_wide AS (
            SELECT wweia_food_category_description AS cat, count(*) AS total
            FROM v_fndds
            WHERE wweia_food_category_description IS NOT NULL
            GROUP BY 1
        )
        SELECT tm.cat, tm.matched
        FROM term_matched tm JOIN catalog_wide cw ON cw.cat = tm.cat
        WHERE (tm.matched::DOUBLE / cw.total) >= {min_specificity}
        ORDER BY tm.matched DESC LIMIT {k}
        """
    ).fetchall()
    catalog_path = str(OFF_SEARCH_TEXT_PARQUET).replace("'", "''")
    catalog_raw_path = str(OFF_PARQUET).replace("'", "''")
    catalog_term_pred = term_predicate_sql("lower(coalesce(product_name, ''))", block_name)
    catalog_rows = con.execute(
        f"""
        WITH term_matched AS (
            SELECT tag, count(*) AS matched FROM (
                SELECT unnest(categories_tags) AS tag
                FROM read_parquet('{catalog_path}')
                WHERE {catalog_term_pred}
            )
            WHERE tag IS NOT NULL AND tag != 'en:null'
            GROUP BY 1
        ),
        catalog_wide AS (
            SELECT tag, count(*) AS total FROM (
                SELECT unnest(categories_tags) AS tag FROM read_parquet('{catalog_raw_path}')
            )
            WHERE tag IS NOT NULL AND tag != 'en:null'
            GROUP BY 1
        )
        SELECT tm.tag, tm.matched
        FROM term_matched tm JOIN catalog_wide cw ON cw.tag = tm.tag
        WHERE (tm.matched::DOUBLE / cw.total) >= {min_specificity}
        ORDER BY tm.matched DESC LIMIT {k}
        """
    ).fetchall()
    return {
        "fndds": [{"value": v, "count": c} for v, c in fndds_rows],
        "catalog": [{"value": v, "count": c} for v, c in catalog_rows],
    }


def _stabilized(prev: dict[str, Any] | None, cur: dict[str, Any]) -> bool:
    if prev is None:
        return False
    delta = agent_loop_settings.stabilization_delta
    return (
        abs(prev["pair_completeness"] - cur["pair_completeness"]) < delta
        and abs(prev["reduction_ratio"] - cur["reduction_ratio"]) < delta
    )


# Floors for select_best_blocking_round, below. Grounded in this project's real
# blocking metrics (see blocking_<block>_round0.json artifacts).
#
# reduction_ratio clusters at 0.99996-0.9999999 across every real block observed.
# FNDDS (~5.4K) x catalog (~4.66M) means even 0.99 still allows up to ~253M candidate
# pairs -- generous headroom above real values, and below the test suite's
# accepted synthetic value of 0.998 (see test_blocking_round_selection.py). This
# floor only catches an order-of-magnitude blowup, not fine differences between
# otherwise healthy rounds.
#
# pair_completeness ranged 0.0-0.85 across real/test blocks. 0.05 catches "recovered
# essentially none of the calibration pairs" without penalizing a modest but real
# score on a small or sparse block.
MIN_REDUCTION_RATIO = 0.99
MIN_PAIR_COMPLETENESS = 0.05


def select_best_blocking_round(rounds: list[BlockingRound]) -> BlockingRound:
    """Pick the best-scoring round across the whole history, not just the last two
    rounds. Comparing only the last two is `_stabilized`/`_select_final_rule`'s
    narrower job: catching a small metric move that hides a real regression.

    This mirrors linking.agent_loop.select_best_round's structure: a later round
    can be a genuine regression on the actual metrics without being "negligibly
    different" from the round before it. Without this check, the loop would just
    ship whatever `rounds[-1]` happened to be.

    Rounds are scored as (usable pair_completeness, usable reduction_ratio,
    balanced score), in that priority order:
      - A rule that recovers almost none of the calibration pairs is unusable,
        regardless of how clean reduction_ratio looks. This mirrors linking's
        "zero confident real-world matches" disqualifier. Floored at
        MIN_PAIR_COMPLETENESS.
      - A rule so broad it barely reduces the candidate pool overwhelms
        downstream splink training regardless of recall. Floored at
        MIN_REDUCTION_RATIO.
      - Among rounds clearing both floors, maximize the harmonic mean of the two.
        pair_completeness and reduction_ratio pull in different directions
        (recall vs. selectivity), like linking's own precision/recall. An
        f1-style balance, not a simple average, penalizes a round that is great
        on one metric and poor on the other.
    """

    def _score(r: BlockingRound) -> tuple[bool, bool, float]:
        pc = r.metrics.get("pair_completeness") or 0.0
        rr = r.metrics.get("reduction_ratio") or 0.0
        balance = (2 * pc * rr / (pc + rr)) if (pc + rr) > 0 else 0.0
        return (pc >= MIN_PAIR_COMPLETENESS, rr >= MIN_REDUCTION_RATIO, balance)

    return max(rounds, key=_score)


def _select_final_rule(rounds: list[BlockingRound], seed_round: BlockingRound | None = None) -> dict[str, Any]:
    """Pick which round's rule to materialize as the block's final definition.

    If the loop stopped because the last round's metrics were negligibly
    different from the round before it (per `_stabilized`), rather than
    because it ran out of rounds, that last round is not trusted on its own
    merits. A revision that moves the calibration-proxy metrics by only a
    hair may still carry a precision risk the proxy metric cannot see.
    Verified case (real LLM, LLM_DEVICE=ollama, yogurt block): a revision
    added "plain" as an FNDDS keyword, moving pair_completeness by only
    +0.007 (under the default 0.01 stabilization delta, so the loop
    stopped), while pulling in 69 new false positives (muffins, waffles,
    chicken wings, oatmeal, potato chips), because "plain" is also a common
    qualifier for many unrelated foods. In this case the last round is
    excluded from consideration entirely, not replaced with the round right
    before it: an earlier round could still be the best one on the merits,
    and select_best_blocking_round finds it. This "stabilized" check only
    ever compares two real rounds (needs len(rounds) >= 2). It does not fire
    for "round 0 barely changed from the seed" with only one real round;
    `seed_round` (below) protects that case differently, by competing
    directly as a candidate.

    `seed_round` is the hand-curated seed rule (see seed_rules.py), scored
    the same way as any other round and included as a baseline candidate,
    not just a starting point shown to the LLM. Verified gap this closes
    (breaded_vegetables, LLM_DEVICE=databricks): the seed scored
    n_fndds_block=16/n_catalog_block=89/pair_completeness=0.030, and the
    LLM's first proposal (round 0) came back worse on every axis
    (10/53/0.006, having also dropped every exclude_keyword). Round 0 used
    to be compared only against other LLM rounds, never against the seed it
    was refining, so this regression had nothing to catch it.

    Otherwise, when the loop ran through every round without stabilizing, or
    stopped for another reason, every round and the seed are fair
    candidates, and select_best_blocking_round picks among all of them. This
    protects against a later round, or round 0 itself, being a real
    regression. The old version of this function took `rounds[-1]`
    unconditionally in this case, with no such check.
    """
    candidates = ([seed_round] if seed_round else []) + rounds
    if len(rounds) >= 2 and _stabilized(rounds[-2].metrics, rounds[-1].metrics):
        candidates = [c for c in candidates if c is not rounds[-1]]
    return select_best_blocking_round(candidates).rule


def materialize_block(con: duckdb.DuckDBPyConnection, block_name: str, rule: dict[str, Any]) -> dict[str, int]:
    """Write the FNDDS and catalog record subsets passing the final rule to data/blocks/."""
    BLOCKS_DIR.mkdir(parents=True, exist_ok=True)
    # Matched against the raw `description` column (qualified, since both joined
    # tables have one), not the fndds_search_text blob that also folds in WWEIA
    # category / additional_description text. That field is full of boilerplate
    # variant annotations ("all flavors", "multigrain, whole grain, whole wheat")
    # shared across many unrelated food categories. Keywords mined from real
    # descriptions (e.g. "fruit", "whole") matched unrelated records (chicken,
    # pasta, cookies) when tested against the concatenated blob. See rules.py's
    # module docstring.
    fndds_pred = fndds_predicate_sql(rule, text_col="f.description", category_col="f.wweia_food_category_description")
    catalog_pred = catalog_predicate_sql(rule, text_col="search_text")

    fndds_out = str(BLOCKS_DIR / f"{block_name}_fndds.parquet").replace("'", "''")
    catalog_out = str(BLOCKS_DIR / f"{block_name}_catalog.parquet").replace("'", "''")

    con.execute(
        f"""
        COPY (
            SELECT f.*, s.fndds_search_text
            FROM v_fndds f
            JOIN fndds_search s ON s.fdc_id = f.fdc_id
            WHERE {fndds_pred}
        ) TO '{fndds_out}' (FORMAT PARQUET)
        """
    )
    con.execute(f"COPY (SELECT * FROM catalog_search WHERE {catalog_pred}) TO '{catalog_out}' (FORMAT PARQUET)")

    n_fndds = con.execute(f"SELECT count(*) FROM read_parquet('{fndds_out}')").fetchone()[0]
    n_catalog = con.execute(f"SELECT count(*) FROM read_parquet('{catalog_out}')").fetchone()[0]
    log.info("Materialized block '%s': %d FNDDS records, %d catalog records", block_name, n_fndds, n_catalog)
    return {"n_fndds": n_fndds, "n_catalog": n_catalog}


def run_blocking_agent(
    block_name: str,
    client: ChatClient | None = None,
    linking_feedback: str | None = None,
    run_dir: Path | None = None,
) -> list[BlockingRound]:
    """Run the blocking agent loop for one block.

    `run_dir` is where this run's artifacts (blocking_round<N>.json) are
    written: data/artifacts/<block_name>/<run_id>/. It defaults to a fresh
    directory (own new_run_id()) for a standalone call, e.g.
    scripts/05_run_blocking_agent.py. outer_loop.py passes the same run_dir
    it uses for attributes/linking, so one outer-loop invocation's artifacts
    all land in one run folder."""
    run_dir = run_dir or run_artifacts_dir(block_name, new_run_id())
    client = client or get_llm_client()
    profiling.build(force=False)  # No-op if already built; see scripts/03_build_fdc_db.py.
    con = duckdb.connect(str(FDC_DUCKDB_PATH))
    catalog_path = str(OFF_SEARCH_TEXT_PARQUET).replace("'", "''")
    con.execute(f"CREATE OR REPLACE VIEW catalog_search AS SELECT * FROM read_parquet('{catalog_path}')")
    con.execute(
        """
        CREATE OR REPLACE VIEW fndds_search AS
        SELECT fdc_id, description, wweia_food_category_description, additional_description,
               lower(coalesce(description, '') || ' ' ||
                     coalesce(wweia_food_category_description, '') || ' ' ||
                     coalesce(additional_description, '')) AS fndds_search_text
        FROM v_fndds
        """
    )

    fndds_samples, catalog_samples = _sample_texts(con, block_name)
    category_options = _category_options(con, block_name)
    corpus_stats = {
        # FNDDS has only ~5.4K rows total, so this is an informational top-k, not a
        # hard genericness bar. See profiling.generic_term_min_doc_count's docstring.
        "fndds": {"n_records": profiling.n_records("fndds"), "catalog_wide_common_terms": profiling.high_frequency_terms("fndds")},
        # The catalog side has ~4.66M rows, so this uses an absolute doc-count floor, not a fixed
        # top-k, so a broad term like "green"/"black" isn't missed just for ranking
        # outside the top 40.
        "catalog": {
            "n_records": profiling.n_records("catalog"),
            "catalog_wide_common_terms": profiling.high_frequency_terms(
                "catalog", min_doc_count=profiling.generic_term_min_doc_count("catalog")
            ),
        },
    }

    rounds: list[BlockingRound] = []
    # `seed_rule` is None for most blocks (fully LLM-proposed, as originally
    # designed), or a hand-curated starting point for a block with an entry in
    # seed_rules.json (e.g. exclude_keywords already known to be needed). See
    # seed_rules.py's docstring. "fndds"/"catalog" only seed round 0. "notes"
    # (below) is echoed every round instead, since it is persistent domain
    # guidance, not rule state the LLM revises round over round. Only the
    # recognized rule keys are kept: seed_rules.json may also carry a
    # documentation-only "exclude_keywords_rationale" per side that should not
    # be echoed into the prompt as if it were part of the rule schema.
    seed_rule = get_seed_rule(block_name)
    prev_rule: dict[str, Any] | None = (
        {
            side: {k: seed_rule[side][k] for k in ("keywords", "categories", "exclude_keywords") if k in seed_rule[side]}
            for side in ("fndds", "catalog")
        }
        if seed_rule
        else None
    )
    notes = get_seed_notes(block_name)
    prev_metrics: dict[str, Any] | None = None

    # The seed itself, scored as a baseline candidate for final selection below.
    # Given round=-1 and never persisted as an artifact, since it is not a round
    # the loop ran, just a reference point. Not included in the returned `rounds`
    # list, only in the separate candidate pool `_select_final_rule` chooses
    # from. Verified gap this closes (breaded_vegetables, LLM_DEVICE=databricks):
    # a hand-curated seed scored n_fndds_block=16/n_catalog_block=89/
    # pair_completeness=0.030, and the LLM's first proposal (round 0) came back
    # worse on every axis (10/53/0.006, having also dropped every
    # exclude_keyword). Round 0 used to be compared only against other LLM
    # rounds, never against the seed it was refining, so that regression would
    # have shipped as the final rule unchecked.
    seed_round = BlockingRound(round=-1, rule=prev_rule, metrics=evaluate_rule(block_name, seed_rule), rationale="unmodified seed rule (baseline)") if seed_rule else None

    for round_idx in range(agent_loop_settings.max_rounds):
        temperature = round_temperature(round_idx, has_prior_state=prev_rule is not None)
        log.info(
            "Generating blocking attributes for '%s' round %d: asking the LLM to %s the blocking rule (temperature=%.2f)",
            block_name,
            round_idx,
            "propose" if prev_rule is None else "revise",
            temperature,
        )
        try:
            if prev_rule is None:
                # Nothing to keep/drop/add-to yet. This is the single "propose from
                # scratch" call, unchanged from before the decomposed-revision work.
                sys_p, user_p = build_blocking_prompt(
                    block_name,
                    fndds_samples,
                    catalog_samples,
                    previous_rule=None,
                    metrics=None,
                    corpus_stats=corpus_stats,
                    category_options=category_options,
                    notes=notes,
                    linking_feedback=linking_feedback,
                )
                response = client.complete_json(sys_p, user_p, temperature=temperature)
                rule = {"fndds": response["fndds"], "catalog": response["catalog"]}
                rationale = response.get("rationale", "")
            else:
                # Decomposed revision (see blocking/revision.py): keep/drop every
                # existing item, then propose new items to add, then Python merges.
                rule, rationale = revise_rule(
                    client,
                    block_name,
                    prev_rule,
                    fndds_samples,
                    catalog_samples,
                    prev_metrics,
                    corpus_stats,
                    category_options,
                    notes,
                    linking_feedback,
                    temperature,
                )
        except Exception:
            # A real LLM backend can fail a round outright, e.g. a reasoning model
            # exhausting its token budget mid-thought and never emitting valid JSON
            # (observed against Ollama/qwen3 on this project's blocking prompt).
            # Rounds already completed and materialized as artifacts are still
            # useful, so one bad round should not discard them. It is only a real
            # problem if round 0 itself fails, since there is nothing to fall back
            # to yet, so that case still propagates.
            if not rounds:
                raise
            log.exception(
                "Round %d failed for block '%s'; stopping here and using the best "
                "round completed so far instead of retrying indefinitely.",
                round_idx,
                block_name,
            )
            break

        metrics = evaluate_rule(block_name, rule)
        rounds.append(BlockingRound(round=round_idx, rule=rule, metrics=metrics, rationale=rationale))
        # A concise, always-INFO summary of what this round selected. Distinct from
        # the full prompt/response dump at DEBUG (see llm/client.py) and from
        # _write_artifact's full-fidelity JSON below. This is the one line to scan
        # to see how the rule evolved round over round, without opening every
        # artifact file.
        log.info(
            "block '%s' round %d selected blocking rule: "
            "fndds keywords=%s categories=%s exclude_keywords=%s | "
            "off keywords=%s categories=%s exclude_keywords=%s",
            block_name,
            round_idx,
            rule["fndds"].get("keywords"),
            rule["fndds"].get("categories"),
            rule["fndds"].get("exclude_keywords"),
            rule["catalog"].get("keywords"),
            rule["catalog"].get("categories"),
            rule["catalog"].get("exclude_keywords"),
        )
        _write_artifact(run_dir, rounds[-1])

        if _stabilized(prev_metrics, metrics):
            log.info("Blocking loop for '%s' stabilized after round %d", block_name, round_idx)
            break
        prev_rule, prev_metrics = rule, metrics

    final_rule = _select_final_rule(rounds, seed_round)
    if final_rule is not rounds[-1].rule:
        all_candidates = ([seed_round] if seed_round else []) + rounds
        final_round = next(r for r in all_candidates if r.rule is final_rule)
        if final_round.round == -1:
            log.info(
                "block '%s': round %d wasn't the best round produced -- using the "
                "unmodified seed rule instead (see _select_final_rule/"
                "select_best_blocking_round's docstrings)",
                block_name, rounds[-1].round,
            )
        else:
            log.info(
                "block '%s': round %d wasn't the best round produced -- using round %d's "
                "rule instead (see _select_final_rule/select_best_blocking_round's "
                "docstrings)",
                block_name,
                rounds[-1].round,
                final_round.round,
            )
    materialize_block(con, block_name, final_rule)
    con.close()
    client.log_usage_summary(label=f"{block_name} blocking, cumulative")
    return rounds


def _write_artifact(run_dir: Path, r: BlockingRound) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"blocking_round{r.round}.json"
    path.write_text(json.dumps(asdict(r), indent=2))
    log.info("Wrote %s", path)
