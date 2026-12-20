"""Оценка качества retrieval на фиксированном наборе эталонов."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from .context import CATALOG, build_context, read_catalog

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "tests" / "cases.json"


def evaluate(cases: list[dict], catalog: list[dict], k: int) -> dict:
    if not cases:
        raise ValueError("Тестовый набор пуст")
    known = {v["id"] for v in catalog if v["status"] == "open"}
    seen = set()
    rows = []
    for case in cases:
        case_id = case["id"]
        if case_id in seen:
            raise ValueError(f"Повторный ID кейса: {case_id}")
        seen.add(case_id)
        expected = set(case["expected_ids"])
        expected_status = case["expected_status"]
        if (
            not expected <= known or len(expected) != len(case["expected_ids"])
            or expected_status not in {"ok", "no_matches", "needs_clarification"}
            or (bool(expected) != (expected_status == "ok"))
        ):
            raise ValueError(f"Некорректная разметка: {case_id}")
        result = build_context(case["query"], catalog, k)
        actual = [record["id"] for record in result["vacancies"]]
        retrieved = set(actual)
        hit = len(expected & retrieved)
        status_correct = result["status"] == expected_status
        # Выдача — до K записей, расширенных полосой ничьих на границе среза:
        # лишних ID быть не должно, а найденных релевантных — не меньше min(K, эталона).
        strict_success = (
            status_correct and len(actual) == len(retrieved)
            and not retrieved - expected and hit >= min(k, len(expected))
        )
        rows.append({
            "id": case_id, "category": case["category"],
            "expected_ids": case["expected_ids"], "actual_ids": actual,
            "expected_status": expected_status, "actual_status": result["status"],
            "recall_at_k": hit / len(expected) if expected else None,
            "recall_ceiling": min(k, len(expected)) / len(expected) if expected else None,
            "hit_at_k": int(hit > 0) if expected else None,
            "precision": hit / len(actual) if actual else (0.0 if expected else None),
            "missing_ids": sorted(expected - retrieved),
            "unexpected_ids": sorted(retrieved - expected),
            "status_correct": status_correct,
            "success": strict_success,
        })

    positives = [r for r in rows if r["expected_ids"]]
    negatives = [r for r in rows if not r["expected_ids"]]
    def avg(items, key):
        values = [r[key] for r in items if r[key] is not None]
        return mean(values) if values else None

    summary = {
        "k": k,
        "total_cases": len(rows),
        "catalog_size": len(catalog),
        "open_vacancies": len(known),
        "positive_cases": len(positives),
        "negative_cases": len(negatives),
        "macro_recall_at_k": avg(positives, "recall_at_k"),
        "macro_recall_ceiling": avg(positives, "recall_ceiling"),
        "hit_rate_at_k": avg(positives, "hit_at_k"),
        "macro_precision_returned": avg(positives, "precision"),
        "negative_correct": sum(r["success"] for r in negatives),
        "status_correct": sum(r["status_correct"] for r in rows),
        "strict_success_count": sum(r["success"] for r in rows),
        "strict_success_rate": avg(rows, "success"),
        "expanded_cases": sum(len(r["actual_ids"]) > k for r in rows),
        "category_counts": dict(Counter(r["category"] for r in rows)),
    }
    return {"summary": summary, "cases": rows}


def markdown_report(report: dict) -> str:
    s = report["summary"]
    k = s["k"]
    f = lambda x: "—" if x is None else f"{x:.1%}"
    lines = [
        "# Фактические результаты проверки", "",
        f"Сформировано командой `python -m checkpoint2.evaluate --k {k} --output checkpoint2/results`.", "",
        f"- Каталог: {s['catalog_size']} записей, открытых — {s['open_vacancies']}.",
        f"- Тесты: {s['total_cases']}, с релевантными вакансиями — {s['positive_cases']}, "
        f"без вакансий или недостаточно данных — {s['negative_cases']}.",
        f"- **Macro Recall@{k}: {f(s['macro_recall_at_k'])}**.",
        f"- Теоретический максимум Macro Recall@{k} при данной разметке: {f(s['macro_recall_ceiling'])}.",
        f"- Hit Rate@{k}: {f(s['hit_rate_at_k'])}.",
        f"- Macro Precision по возвращенным записям: {f(s['macro_precision_returned'])}.",
        f"- Корректная обработка отрицательных/неполных запросов: {s['negative_correct']}/{s['negative_cases']}.",
        f"- Совпадение статуса: {s['status_correct']}/{s['total_cases']}.",
        f"- Строгий критерий успеха: {s['strict_success_count']}/{s['total_cases']} ({f(s['strict_success_rate'])}).",
        f"- Выдача расширена полосой ничьих на границе K в случаях: {s['expanded_cases']}.",
        "", "## Результаты по каждому примеру", "",
        "| Кейс | Эталонные ID | Возвращенные ID (по рангу) | Ожид./факт. статус | Recall | Успех | Не найдено | Лишние |",
        "|---|---|---|---|---:|---|---|---|",
    ]
    fmt = lambda values: ", ".join(values) or "—"
    for r in report["cases"]:
        lines.append(
            f"| {r['id']} | {fmt(r['expected_ids'])} | {fmt(r['actual_ids'])} | "
            f"{r['expected_status']} / {r['actual_status']} | {f(r['recall_at_k'])} | "
            f"{'да' if r['success'] else 'нет'} | {fmt(r['missing_ids'])} | {fmt(r['unexpected_ids'])} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    result = evaluate(cases, read_catalog(args.catalog), args.k)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "measurements.md").write_text(markdown_report(result), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
