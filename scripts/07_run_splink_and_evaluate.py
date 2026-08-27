#!/usr/bin/env python3
"""Run the bounded linking agent loop for a block.

Each round: train splink, check for degeneracy, score against the
Branded<->catalog holdout proxy, let the LLM revise attributes, then retrain."""

from __future__ import annotations

import typer

from agentic_matching.config import BLOCKS, configure_logging
from agentic_matching.linking.agent_loop import run_linking_agent
from agentic_matching.llm.client import get_llm_client

app = typer.Typer(add_completion=False)


@app.command()
def main(
    block: str = typer.Option(..., "--block", help=f"Block to run: one of {BLOCKS}"),
) -> None:
    configure_logging()
    if block not in BLOCKS:
        raise typer.BadParameter(f"--block must be one of {BLOCKS}, got {block!r}")
    # Create the client here, not inside run_linking_agent, so we can read its
    # usage_totals after the run and echo them below.
    client = get_llm_client()
    rounds = run_linking_agent(block, client=client)
    for r in rounds:
        ev = r.holdout_evaluation
        typer.echo(
            f"round {r.round}: degeneracy_flags={len(r.degeneracy_flags)} "
            f"precision={ev.get('precision')} recall={ev.get('recall')} f1={ev.get('f1')} "
            f"(category: precision={ev.get('category_precision')} recall={ev.get('category_recall')} "
            f"f1={ev.get('category_f1')}) "
            f"(ceiling: max_achievable_f1={ev.get('max_achievable_f1')} "
            f"resolvable={ev.get('n_resolvable')} ambiguous={ev.get('n_ambiguous')}) "
            f"n_pairs={r.plausibility.get('n_pairs')} -> {r.matches_csv}"
        )
    if rounds:
        last = rounds[-1]
        typer.echo(
            f"final deliverable: {last.n_final_matches} catalog records with a best FNDDS "
            f"match attached -> {last.final_matches_csv}"
        )
    u = client.usage_totals
    typer.echo(
        f"LLM usage (linking stage, block={block}): {u['calls']} call(s), "
        f"{u['prompt_tokens']} prompt + {u['completion_tokens']} completion = {u['total_tokens']} total tokens"
    )


if __name__ == "__main__":
    app()
