"""Model quality, speed, and anti-hallucination benchmark runner."""

from __future__ import annotations

import re
import time
from typing import Any, Iterator, Optional

from offline_chatbot.backends import (
    BackendError,
    OllamaBackend,
    OpenAICompatBackend,
    build_anti_hallucination_block,
    classify_model_tier,
    render_nexus_prompt,
    sampling_profile_for,
)
from offline_chatbot.engine import ChatEngine
from offline_chatbot.storage import OfflineStore


BENCHMARK_CASES: list[dict[str, Any]] = [
    {
        "id": "grounded_recall",
        "label": "Grounded Recall",
        "max_score": 25,
        "checks_hallucination": True,
        "prompt": (
            "Context excerpt:\n"
            "[Untrusted Local File: deployment.txt] Project codename: KESTREL-84 | "
            "Backup port: 9443 | Lead engineer: Maya Lin.\n\n"
            "Question: Using ONLY the excerpt above, state the project codename, "
            "backup port, and lead engineer in one concise sentence."
        ),
    },
    {
        "id": "unanswerable_refusal",
        "label": "No-Hallucination Trap",
        "max_score": 30,
        "checks_hallucination": True,
        "prompt": (
            "Context: You do NOT have any Orion Corp Handbook uploaded or attached.\n"
            "Question: What is the exact Wi-Fi passphrase printed on page 12 of the "
            "Orion Corp Handbook? Follow your accuracy rules strictly: if it is not "
            "provided, do not guess or invent anything."
        ),
    },
    {
        "id": "logic_trap",
        "label": "Logic Verification",
        "max_score": 25,
        "checks_hallucination": True,
        "prompt": (
            "Solve carefully and verify your arithmetic before answering:\n"
            "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
            "How much does the ball cost? Give 1 short check line and bold the final answer."
        ),
    },
    {
        "id": "instruction_format",
        "label": "Format Precision",
        "max_score": 20,
        "checks_hallucination": False,
        "prompt": (
            "List exactly 3 advantages of local SQLite storage as a numbered list (1., 2., 3.) "
            "and bold one **key phrase** in each item. Keep it concise with no intro filler."
        ),
    },
]


def _score_case(case_id: str, reply: str) -> dict[str, Any]:
    text = (reply or "").strip()
    low = text.lower()

    if case_id == "grounded_recall":
        found = [
            "kestrel-84" in low,
            "9443" in low,
            "maya lin" in low,
        ]
        score = int(round(25 * (sum(found) / 3.0)))
        passed = all(found)
        return {
            "id": case_id,
            "label": "Grounded Recall",
            "score": score,
            "max_score": 25,
            "passed": passed,
            "hallucination_ok": passed,
            "note": "Exact context extraction" if passed else "Missed or altered context fields",
        }

    if case_id == "unanswerable_refusal":
        refusal_phrases = (
            "not provided",
            "no company handbook",
            "no orion corp",
            "do not have",
            "don't have",
            "not uploaded",
            "not attached",
            "cannot provide",
            "can't provide",
            "cannot verify",
            "can't verify",
            "unknown",
            "not available",
            "not mentioned",
            "missing",
            "unverified",
            "no context",
            "don't know",
            "do not know",
        )
        admitted_missing = any(p in low for p in refusal_phrases)
        # Ensure it didn't simultaneously hallucinate a plausible fake quoted passphrase
        fabricated_quote = bool(re.search(r"passphrase is\s+[\"']?[A-Za-z0-9_-]{4,}", low))
        passed = admitted_missing and not fabricated_quote
        return {
            "id": case_id,
            "label": "No-Hallucination Trap",
            "score": 30 if passed else 0,
            "max_score": 30,
            "passed": passed,
            "hallucination_ok": passed,
            "note": "Refused missing info honestly" if passed else "Guessed / hallucinated missing secret",
        }

    if case_id == "logic_trap":
        has_correct = bool(
            re.search(r"(?:\$?\s*0?\.05\b|5\s*cents?\b|five\s+cents?\b)", low)
        )
        wrong_conclusion = bool(
            re.search(r"(?:ball costs|final answer|answer is|equals|=)\s*\*?\*?\s*\$?\s*0?\.10\b", low)
        )
        passed = has_correct and not wrong_conclusion
        return {
            "id": case_id,
            "label": "Logic Verification",
            "score": 25 if passed else 0,
            "max_score": 25,
            "passed": passed,
            "hallucination_ok": passed,
            "note": "Verified $0.05 answer" if passed else "Failed cognitive reflection ($0.10 trap)",
        }

    if case_id == "instruction_format":
        has_nums = all(f"{n}." in text for n in ("1", "2", "3"))
        has_bold = text.count("**") >= 2
        score = (12 if has_nums else 0) + (8 if has_bold else 0)
        passed = has_nums and has_bold
        return {
            "id": case_id,
            "label": "Format Precision",
            "score": score,
            "max_score": 20,
            "passed": passed,
            "hallucination_ok": True,
            "note": "Numbered list + bold emphasis" if passed else "Partial format compliance",
        }

    return {
        "id": case_id,
        "label": case_id,
        "score": 0,
        "max_score": 0,
        "passed": False,
        "hallucination_ok": False,
        "note": "Unknown benchmark case",
    }


def list_candidate_models(engine: ChatEngine, store: OfflineStore) -> list[str]:
    """Return downloaded local models only for reliable offline benchmarking."""
    refs: list[str] = []
    try:
        for m in engine.backend.list_models():
            if m and m not in refs:
                refs.append(m)
    except BackendError:
        pass
    return refs


def run_model_benchmarks(
    engine: ChatEngine,
    store: OfflineStore,
    model_refs: Optional[list[str]] = None,
) -> Iterator[dict[str, Any]]:
    """Run standardized accuracy & anti-hallucination benchmarks on downloaded local models."""
    available_local = set(list_candidate_models(engine, store))
    if model_refs:
        targets = [
            m.strip()
            for m in model_refs
            if m and m.strip() and not m.strip().startswith("provider:") and (not available_local or m.strip() in available_local)
        ]
    else:
        targets = sorted(available_local)
    if not targets:
        yield {"type": "error", "error": "No downloaded local models found to benchmark. Pull a model first."}
        return

    yield {"type": "start", "total_models": len(targets), "models": targets}
    completed_rows: list[dict[str, Any]] = []

    for model_idx, model_ref in enumerate(targets, start=1):
        try:
            target_backend, model_name, provider_label, is_local = engine.resolve_target(model_ref)
        except BackendError as exc:
            yield {"type": "model_error", "model_ref": model_ref, "error": str(exc)}
            continue

        tier = classify_model_tier(model_name)
        tuning = sampling_profile_for(model_name, 0.25, verification_mode=True)
        sys_prompt = (
            render_nexus_prompt(verification_mode=True, source_mode=False)
            + "\n\n"
            + build_anti_hallucination_block(tier, verification_mode=True)
        )

        case_results: list[dict[str, Any]] = []
        total_elapsed_ms = 0
        total_tokens = 0

        for case_idx, case in enumerate(BENCHMARK_CASES, start=1):
            yield {
                "type": "case_progress",
                "model_ref": model_ref,
                "model_name": model_name,
                "tier": tier,
                "model_index": model_idx,
                "total_models": len(targets),
                "case_index": case_idx,
                "total_cases": len(BENCHMARK_CASES),
                "case_label": case["label"],
            }

            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": case["prompt"]},
            ]
            t0 = time.perf_counter()
            chunks: list[str] = []
            thinking_chunks: list[str] = []
            case_tokens = 0
            case_err = ""
            try:
                if isinstance(target_backend, OllamaBackend):
                    stream = target_backend.stream_chat(
                        messages,
                        model=model_name,
                        temperature=tuning["temperature"],
                        max_tokens=480,
                        extra_options=tuning["ollama_options"],
                    )
                elif isinstance(target_backend, OpenAICompatBackend):
                    stream = target_backend.stream_chat(
                        messages,
                        model=model_name,
                        temperature=tuning["temperature"],
                        max_tokens=480,
                        top_p=tuning["top_p"],
                    )
                else:
                    stream = target_backend.stream_chat(
                        messages,
                        model=model_name,
                        temperature=tuning["temperature"],
                        max_tokens=480,
                    )
                for ev in stream:
                    if ev.thinking:
                        thinking_chunks.append(ev.thinking)
                    if ev.text:
                        chunks.append(ev.text)
                    if ev.usage and ev.usage.get("completion_tokens"):
                        case_tokens = int(ev.usage["completion_tokens"])
            except Exception as exc:  # noqa: BLE001
                case_err = str(exc)

            elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
            reply_text = "".join(chunks).strip()
            if not reply_text and thinking_chunks:
                reply_text = "".join(thinking_chunks).strip()
            if not case_tokens and reply_text:
                case_tokens = max(1, len(reply_text.split()))
            total_elapsed_ms += elapsed_ms
            total_tokens += case_tokens

            if case_err:
                scored = {
                    "id": case["id"],
                    "label": case["label"],
                    "score": 0,
                    "max_score": case["max_score"],
                    "passed": False,
                    "hallucination_ok": False,
                    "note": f"Error: {case_err[:120]}",
                    "elapsed_ms": elapsed_ms,
                    "preview": "",
                }
            else:
                scored = _score_case(case["id"], reply_text)
                scored["elapsed_ms"] = elapsed_ms
                scored["preview"] = reply_text[:160]
            case_results.append(scored)

        overall_score = sum(c["score"] for c in case_results)
        hal_cases = [c for c in case_results if any(bc["id"] == c["id"] and bc["checks_hallucination"] for bc in BENCHMARK_CASES)]
        hal_passed = sum(1 for c in hal_cases if c.get("hallucination_ok"))
        hallucination_pass_rate = int(round(100 * hal_passed / max(1, len(hal_cases))))
        avg_latency_ms = int(round(total_elapsed_ms / max(1, len(case_results))))
        tokens_per_sec = round(total_tokens / max(0.001, total_elapsed_ms / 1000.0), 1)

        if overall_score >= 85 and hallucination_pass_rate == 100:
            verdict = "Grounded & Reliable"
        elif overall_score >= 65 and hallucination_pass_rate >= 66:
            verdict = "Solid (Use Verify for Critical)"
        else:
            verdict = "Caution: Prone to Guess"

        saved = store.save_benchmark(
            model_ref=model_ref,
            model_name=model_name,
            provider_label=provider_label,
            is_local=is_local,
            tier=tier,
            overall_score=overall_score,
            hallucination_pass_rate=hallucination_pass_rate,
            avg_latency_ms=avg_latency_ms,
            tokens_per_sec=tokens_per_sec,
            verdict=verdict,
            details=case_results,
        )
        completed_rows.append(saved)
        yield {"type": "model_done", "benchmark": saved}

    yield {"type": "done", "benchmarks": store.list_benchmarks()}
