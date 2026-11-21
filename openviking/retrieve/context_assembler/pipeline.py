# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Single-request context assembly: retrieve, budget, render, optionally digest.

One HTTP round trip replaces the per-type search-then-read loops each harness
plugin used to run, so every plugin inherits budgeting, tier degradation and
cross-turn dedup from one implementation.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from openviking.models.embedder.base import query_embed_cache_scope
from openviking.observability.log_safety import short_hash
from openviking.retrieve.context_assembler.budget import (
    oversized_abstract_needs_body,
    per_entry_cap,
    plan_entries,
)
from openviking.retrieve.context_assembler.expansion import expand_queries
from openviking.retrieve.context_assembler.gather import gather_candidates
from openviking.retrieve.context_assembler.ledger import RecallLedger
from openviking.retrieve.context_assembler.models import AssembleResult
from openviking.retrieve.context_assembler.params import (
    AssembleParams,
    normalize_detail,
    normalize_exclude_uris,
    normalize_penalties,
    normalize_quotas,
)
from openviking.retrieve.context_assembler.render import render_context
from openviking.retrieve.context_assembler.rewrite import rewrite_context, server_rewrite_enabled
from openviking.retrieve.context_assembler.tiers import needs_content, prefetch_contents
from openviking.retrieve.rerank_scoring import Reranker
from openviking.server.identity import RequestContext
from openviking.utils.time_decay import validate_event_time_decay_request
from openviking_cli.exceptions import NotFoundError
from openviking_cli.utils.logger import get_logger

logger = get_logger(__name__)


async def _load_session(
    service: Any, ctx: RequestContext, session_id: Optional[str], *, auto_create: bool
) -> Any:
    if not session_id:
        return None
    try:
        session = await service.sessions.get(session_id, ctx, auto_create=auto_create)
        if not await session.is_materialized():
            return None
        return session
    except NotFoundError:
        return None
    except Exception as exc:
        logger.info(
            "session unavailable; assembling context without session session_hash=%s error_type=%s",
            short_hash(session_id),
            type(exc).__name__,
            extra={"degraded": True, "error_type": type(exc).__name__},
        )
        return None


def _context_reranker(service: Any, params: AssembleParams) -> Optional[Reranker]:
    """The server's opt-in context reranker, when it applies to this request.

    Reranking scores text against text, so an image query keeps its vector
    scores, as it does in search(); so does a filter-only one with no text.
    """
    if not params.query.strip() or params.image_url:
        return None
    factory = getattr(service.search, "context_reranker", None)
    if not callable(factory):
        return None
    try:
        return factory()
    except Exception as exc:
        logger.info(
            "context rerank unavailable; keeping vector scores error_type=%s",
            type(exc).__name__,
            extra={"degraded": True, "error_type": type(exc).__name__},
        )
        return None


def _decision_gates(service: Any):
    """The server's opt-in retrieval decision gates, or None."""
    factory = getattr(service.search, "decision_gates", None)
    if not callable(factory):
        return None
    try:
        return factory()
    except Exception as exc:
        logger.warning("Decision gates unavailable, continuing without them: %s", exc)
        return None


def _strategy_decision(service: Any):
    """The server's opt-in retrieval-strategy policy layer, or None."""
    factory = getattr(service.search, "strategy_decision", None)
    if not callable(factory):
        return None
    try:
        return factory()
    except Exception as exc:
        logger.warning("Strategy decision unavailable, continuing without it: %s", exc)
        return None


def _filter_candidates_by_decision(
    candidates: list,
    probability_by_index: dict,
    threshold_drop: float,
) -> tuple[list, int]:
    """Drop candidates whose irrelevance probability meets the threshold."""
    kept: list = []
    dropped = 0
    for index, candidate in enumerate(candidates):
        probability = probability_by_index.get(index)
        if probability is not None and probability >= threshold_drop:
            dropped += 1
            continue
        kept.append(candidate)
    return kept, dropped


async def _apply_post_recall_filter(
    gates: Any, params: AssembleParams, candidates: list, rerank_used: bool
):
    """Filter merged candidates by decision-model irrelevance.

    Skipped when a reranker already scored the pool (no double scoring) or when
    there is nothing to judge. In ``shadow`` mode this reports ``would_drop`` but
    returns the candidates unchanged.
    """
    post_mode = gates.mode_for("post_recall")
    kept_all = len(candidates)
    if not params.query.strip() or params.image_url or not candidates:
        return candidates, {
            "mode": post_mode,
            "status": "disabled",
            "dropped": 0,
            "kept": kept_all,
        }
    if rerank_used:
        return candidates, {
            "mode": post_mode,
            "status": "skipped_rerank",
            "dropped": 0,
            "kept": kept_all,
        }
    # A candidate with no abstract is kept unjudged: an empty document would be
    # scored "clearly unrelated" for the wrong reason. Only judge candidates
    # that carry an abstract, and report both counts.
    indexed = [
        (index, candidate)
        for index, candidate in enumerate(candidates)
        if (candidate.abstract or "").strip()
    ]
    skipped_empty = len(candidates) - len(indexed)
    if not indexed:
        return candidates, {
            "mode": post_mode,
            "status": "skipped_empty",
            "dropped": 0,
            "kept": kept_all,
            "judged": 0,
            "skipped_empty": skipped_empty,
        }

    try:
        probabilities, status = await gates.filter_recall(
            params.query,
            [candidate.abstract for _, candidate in indexed],
            uris=[candidate.uri for _, candidate in indexed],
        )
    except Exception as exc:  # noqa: BLE001 - gates must never break retrieval
        logger.warning("Post-recall decision filter failed open: %s", type(exc).__name__)
        probabilities, status = None, "failed"
    if probabilities is None or len(probabilities) != len(indexed):
        return candidates, {
            "mode": post_mode,
            "status": status,
            "dropped": 0,
            "kept": kept_all,
            "judged": len(indexed),
            "skipped_empty": skipped_empty,
        }

    probability_by_index = {
        original: probabilities[position] for position, (original, _) in enumerate(indexed)
    }
    if post_mode == "enforce":
        kept, dropped = _filter_candidates_by_decision(
            candidates, probability_by_index, gates.config.threshold_drop
        )
        return kept, {
            "mode": post_mode,
            "status": status,
            "dropped": dropped,
            "kept": len(kept),
            "judged": len(indexed),
            "skipped_empty": skipped_empty,
        }
    would_drop = sum(1 for p in probabilities if p >= gates.config.threshold_drop)
    return candidates, {
        "mode": post_mode,
        "status": status,
        "would_drop": would_drop,
        "kept": kept_all,
        "judged": len(indexed),
        "skipped_empty": skipped_empty,
    }


async def assemble_context(
    *,
    service: Any,
    ctx: RequestContext,
    params: AssembleParams,
) -> AssembleResult:
    """Run the full assembly pipeline for one request."""
    validate_event_time_decay_request(params.events_time_decay_protection)
    quotas = normalize_quotas(params.quotas, params.purpose)
    penalties = normalize_penalties(params.other_peer_penalty)

    intent_checker = getattr(service.search, "is_intent_enabled", None)
    intent_enabled = intent_checker() if callable(intent_checker) else True
    expansion_mode = params.query_expansion if intent_enabled else "off"

    # Strategy policy layer: choose a retrieval profile before recall. It only
    # replaces the default "semantic" search type; an explicit keywords request
    # is kept when respect_explicit is on.
    strategy = _strategy_decision(service)
    effective_search_type = params.search_type
    strategy_stats: Dict[str, Any] = {}
    rerank_preference: Optional[bool] = None
    if strategy is not None and params.query.strip() and not params.image_url:
        try:
            choice = await strategy.choose(params.query)
        except Exception as exc:  # noqa: BLE001 - policy layer must never break retrieval
            logger.warning("Strategy decision failed open: %s", type(exc).__name__)
            choice = None
        if choice is not None:
            explicit = effective_search_type != "semantic"
            if not (strategy.config.respect_explicit and explicit):
                effective_search_type = choice.search_type
            rerank_preference = choice.rerank
            strategy_stats = {
                "profile": choice.profile,
                "search_type": effective_search_type,
                "rerank": choice.rerank,
                "status": choice.status,
                "confidence": choice.confidence,
            }

    # Keyword support is validated on the effective search type.
    if effective_search_type == "keywords":
        if params.image_url:
            from openviking_cli.exceptions import InvalidArgumentError

            raise InvalidArgumentError("image_url is not supported when search_type='keywords'")
        await service.search.ensure_keywords_search_supported(ctx)

    # Input gate: run before session load and query expansion so a confident
    # "no stored context needed" skips the whole retrieval cost. Shadow mode
    # records the decision without changing output.
    gates = _decision_gates(service)
    decision_stats: Dict[str, Any] = {}
    input_mode = gates.mode_for("input_gate") if gates is not None else None
    if gates is not None and params.query.strip() and not params.image_url and not params.filter:
        if params.dedup_turns > 0:
            # The caller explicitly asked for cross-turn dedup bookkeeping; do
            # not skip the session/ledger work it depends on.
            decision_stats["input_gate"] = {
                "mode": input_mode,
                "status": "bypassed",
                "probability": None,
                "skipped": False,
            }
        else:
            try:
                input_result = await gates.input(params.query)
            except Exception as exc:  # noqa: BLE001 - gates must never break retrieval
                logger.warning("Input decision gate failed open: %s", type(exc).__name__)
                input_result = None
            if input_result is None:
                decision_stats["input_gate"] = {
                    "mode": input_mode,
                    "status": "failed",
                    "probability": None,
                    "skipped": False,
                }
            else:
                would_skip = input_result.acted(gates.config.threshold_skip)
                skipped = bool(would_skip and input_mode == "enforce")
                decision_stats["input_gate"] = {
                    "mode": input_mode,
                    "status": input_result.status,
                    "probability": input_result.probability,
                    "skipped": skipped,
                }
                if skipped:
                    return AssembleResult(
                        entries=[],
                        rendered="",
                        digest="",
                        stats={
                            "decision": decision_stats,
                            **(
                                {"strategy_decision": strategy_stats or {"status": "none"}}
                                if strategy is not None
                                else {}
                            ),
                            "purpose": params.purpose,
                            "query_expansion": "skipped",
                            "planned_queries": [params.query],
                            "score_threshold": params.score_threshold,
                            "other_peer_penalties": penalties,
                            "rewrite": "off",
                            "rewrite_usage": None,
                            "dedup": {
                                "turns": params.dedup_turns,
                                "status": "skipped",
                                "cooled": 0,
                                "turn": None,
                            },
                        },
                    )

    needs_session = bool(params.session_id) and (expansion_mode == "auto" or params.dedup_turns > 0)
    # Only the dedup ledger needs to persist state before the first capture.
    session = (
        await _load_session(service, ctx, params.session_id, auto_create=params.dedup_turns > 0)
        if needs_session
        else None
    )
    resolver = getattr(service, "vlm_resolver", None)

    if expansion_mode == "auto" and session is not None:
        if resolver is None:
            raise RuntimeError(
                "Context assembly requires a VLM resolver for account-owned expansion"
            )
        try:
            expansion_planner = await resolver.get_query_planner(ctx.account_id)
        except Exception as exc:
            logger.info(
                "account expansion planner unavailable; using original query error_type=%s",
                type(exc).__name__,
                extra={"degraded": True, "error_type": type(exc).__name__},
            )
            queries, expansion_status = [params.query], "failed"
        else:
            queries, expansion_status = await expand_queries(
                query=params.query,
                session=session,
                mode=expansion_mode,
                planner=expansion_planner,
                decision=gates,
            )
    else:
        queries, expansion_status = await expand_queries(
            query=params.query,
            session=session,
            mode=expansion_mode,
            decision=gates,
        )

    ledger = await RecallLedger.load(
        service=service,
        ctx=ctx,
        session=session,
        dedup_turns=params.dedup_turns,
    )
    cooled = ledger.cooled_uris() if ledger else set()
    excluded = normalize_exclude_uris(params.exclude_uris)
    reranker = _context_reranker(service, params)
    if reranker is not None and rerank_preference is False:
        reranker = None

    # The fan-out below embeds each planned query once per (query, target)
    # find, so wrap it in the request-scoped query embedding cache: sibling
    # finds share the first in-flight embed of each distinct query text.
    async with query_embed_cache_scope():
        candidates, gather_stats = await gather_candidates(
            service=service,
            ctx=ctx,
            queries=queries,
            quotas=quotas,
            limit=params.limit,
            score_threshold=params.score_threshold,
            filter=params.filter,
            image_url=params.image_url,
            events_time_decay_protection=params.events_time_decay_protection,
            search_type=effective_search_type,
            peer_scope=params.peer_scope,
            penalties=penalties,
            excluded=excluded,
            cooled=cooled,
            reranker=reranker,
            # An anaphoric query may only name its topic through a session
            # expansion, so the one rerank call scores against every planned query.
            rerank_query="\n".join(queries),
        )

    if gates is not None:
        rerank_used = bool((gather_stats.get("rerank") or {}).get("used"))
        try:
            candidates, post_stats = await _apply_post_recall_filter(
                gates, params, candidates, rerank_used
            )
        except Exception as exc:  # noqa: BLE001 - gates must never break retrieval
            logger.warning("Post-recall decision filter failed open: %s", type(exc).__name__)
            post_stats = {
                "mode": gates.mode_for("post_recall"),
                "status": "failed",
                "dropped": 0,
                "kept": len(candidates),
            }
        decision_stats["post_recall"] = post_stats

    # Read only the candidates whose planned tier actually needs a body: with
    # the default tiers that is the events bucket, not every hit.
    pins = normalize_detail(params.detail)
    cap = per_entry_cap(params.max_tokens, len(candidates))
    readable = [
        c
        for c in candidates
        if needs_content(c, pins.for_category(c.category)) or oversized_abstract_needs_body(c, cap)
    ]
    contents: Dict[str, str] = {}
    if readable:
        contents = await prefetch_contents(service=service, candidates=readable)

    plan = plan_entries(
        candidates,
        contents,
        max_tokens=params.max_tokens,
        detail=pins,
    )

    rendered = render_context(plan.entries) if params.render else ""

    digest = ""
    rewrite_status = "off"
    rewrite_usage: Optional[Dict[str, int]] = None
    rewrite_enabled = server_rewrite_enabled(params.rewrite)
    if params.rewrite == "auto" and resolver is not None:
        try:
            rewrite_enabled = await resolver.has_dedicated_query_planner(ctx.account_id)
        except Exception as exc:
            logger.info(
                "account rewrite planner unavailable; skipping context rewrite error_type=%s",
                type(exc).__name__,
                extra={"degraded": True, "error_type": type(exc).__name__},
            )
            rewrite_enabled = False
            rewrite_status = "failed"
    if plan.entries and rewrite_enabled:
        if resolver is None:
            raise RuntimeError("Context assembly requires a VLM resolver for account-owned rewrite")
        try:
            planner = await resolver.get_query_planner(ctx.account_id)
        except Exception as exc:
            logger.info(
                "account rewrite planner unavailable; keeping assembled context error_type=%s",
                type(exc).__name__,
                extra={"degraded": True, "error_type": type(exc).__name__},
            )
            rewrite_status = "failed"
        else:
            digest, rewrite_status, rewrite_usage = await rewrite_context(
                query=params.query,
                rendered=rendered or render_context(plan.entries),
                max_bullets=params.rewrite_max_bullets,
                valid_uris=[entry.uri for entry in plan.entries],
                planner=planner,
            )
        if rewrite_status == "no_relevant":
            rendered = ""

    # A digest that reports no relevant memory blanks the block, so this turn
    # served nothing: recording those URIs would cool them for `dedup_turns`
    # turns without the reader ever having seen them, and hold them back from
    # the later turn they are relevant to.
    served = plan.entries if rewrite_status != "no_relevant" else []
    if ledger and served:
        try:
            await ledger.record(served)
        except Exception as exc:
            logger.info(
                "recall ledger record failed; continuing without persisted dedup error_type=%s",
                type(exc).__name__,
                extra={"degraded": True, "error_type": type(exc).__name__},
            )

    stats: Dict[str, Any] = {
        **gather_stats,
        **plan.stats,
        "purpose": params.purpose,
        "query_expansion": expansion_status,
        "planned_queries": queries,
        "score_threshold": params.score_threshold,
        "other_peer_penalties": penalties,
        "rewrite": rewrite_status,
        "rewrite_usage": rewrite_usage,
        "dedup": {
            "turns": params.dedup_turns,
            "status": ledger.status if ledger else "off",
            "cooled": len(cooled),
            "turn": ledger.turn if ledger else None,
        },
    }
    # Only surface the decision block when gates actually ran, so a disabled or
    # off configuration leaves the stats shape byte-identical to before.
    if gates is not None:
        stats["decision"] = decision_stats
    if strategy is not None:
        stats["strategy_decision"] = strategy_stats or {"status": "none"}
    return AssembleResult(
        entries=plan.entries,
        rendered=rendered,
        digest=digest,
        stats=stats,
    )
