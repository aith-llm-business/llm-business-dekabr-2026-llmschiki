"""Сводка по журналу запусков: квантили, токены, стоимость, критерии решённости.

Читает checkpoint3/report/runs.jsonl, пишет checkpoint3/report/summary.json
и checkpoint3/report/quantiles.md. Стоимость берётся из журнала (поле
cost_usd от шлюза); если шлюз её не вернул, считается по тарифам PRICES.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

REPORT = Path(__file__).resolve().parent / "report"
USD_RUB = 81.9040  # ЦБ РФ, 26.12.2026, https://www.cbr.ru/scripts/XML_daily.asp

# Тарифы за 1M токенов (USD): вход/выход. Источники — в README чекпоинта 3.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),        # Anthropic, анонс 07.10.2026
    "gpt-6.1-terra": (1.00, 5.00),           # OpenAI, анонс 26.10.2026
    "google/gemini-4-hydrogen": (1.50, 7.50),  # тариф шлюза (usage.cost)
    "deepseek/deepseek-v4.1-flash": (0.15, 0.20),  # тариф шлюза
    "openai/gpt-oss-120b": (0.15, 0.60),     # OpenAI/Azure; шлюз ~0.13/0.65
    "openai/gpt-oss-20b": (0.075, 0.30),     # OpenAI; шлюз ~0.03/0.13
}


def quantile(sorted_values: list[float], q: float) -> float:
    """Линейная интерполяция между порядковыми статистиками (как numpy default)."""
    if not sorted_values:
        return 0.0
    position = q * (len(sorted_values) - 1)
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def cost_rub(record: dict) -> float:
    if record.get("cost_usd") is not None:
        return record["cost_usd"] * USD_RUB
    model = record["model"]
    in_price, out_price = PRICES[model]
    usd = (record["prompt_tokens"] / 1e6 * in_price
           + record["completion_tokens"] / 1e6 * out_price)
    return usd * USD_RUB


def main() -> None:
    runs = [json.loads(line) for line in (REPORT / "runs.jsonl").open(encoding="utf-8")]
    models = sorted({run["model"] for run in runs})
    per_model: dict[str, list[dict]] = {model: [] for model in models}
    for run in runs:
        per_model[run["model"]].append(run)

    summary = {}
    for model in models:
        rows = per_model[model]
        solved_rows = [r for r in rows if r["solved"]]
        failed = [r for r in rows if not r["solved"]]
        durations = sorted(r["duration_s"] for r in rows)
        inputs = sorted(r["prompt_tokens"] for r in rows)
        outputs = sorted(r["completion_tokens"] for r in rows)
        totals = sorted(r["total_tokens"] for r in rows)
        retry_runs = sum(1 for r in rows if r["n_attempts"] > 1)
        total_cost = sum(cost_rub(r) for r in rows)
        solved_cost = sum(cost_rub(r) for r in solved_rows)
        summary[model] = {
            "runs": len(rows),
            "solved": len(solved_rows),
            "failed": len(failed),
            "fail_reasons": dict(Counter(r["fail_reason"] for r in failed)),
            "runs_with_retries": retry_runs,
            "quantiles": {
                "duration_s": {q: round(quantile(durations, q), 2) for q in (0.5, 0.9, 0.95)},
                "input_tokens": {q: round(quantile(inputs, q)) for q in (0.5, 0.9, 0.95)},
                "output_tokens": {q: round(quantile(outputs, q)) for q in (0.5, 0.9, 0.95)},
                "total_tokens": {q: round(quantile(totals, q)) for q in (0.5, 0.9, 0.95)},
            },
            "sum_input_tokens": sum(r["prompt_tokens"] for r in rows),
            "sum_output_tokens": sum(r["completion_tokens"] for r in rows),
            "sum_reasoning_tokens": sum(r["reasoning_tokens"] for r in rows),
            "total_cost_rub": round(total_cost, 4),
            "cost_per_solved_rub": (round(solved_cost / len(solved_rows), 6)
                                    if solved_rows else None),
        }

    (REPORT / "summary.json").write_text(
        json.dumps({"usd_rub": USD_RUB, "models": summary}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")

    lines = [
        "# Квантили по журналу запусков", "",
        "Метод: линейная интерполяция между порядковыми статистиками "
        "(квантиль q при n значениях лежит в позиции q·(n−1) отсортированного ряда; "
        "значение интерполируется между соседними элементами). Общая формула: "
        "`Q(q) = x[⌊p⌋] + (x[⌈p⌉] − x[⌊p⌋])·(p − ⌊p⌋)`, `p = q·(n−1)`.",
        "",
        "Надёжность p95: выборка n = 34 запуска на модель; позиция p95 — 0,95·33 = 31,35, "
        "то есть между 32-й и 33-й порядковыми статистиками: p95 почти совпадает с максимумом "
        "и сдвигается на ~3% при изменении одного крайнего значения. Оценку стоит считать "
        "грубой (погрешность единицы процентов); для устойчивой p95 (±1–2%) нужно n ≥ 100–200 запусков.",
        "",
        "Одна строка — одна модель; токены и стоимость суммированы по всем попыткам запуска.",
        "",
        "| Модель | Запусков | Решено | Ошибок | Повторных попыток | Время p50, с | p90, с | p95, с |"
        " Вход p50 | p90 | p95 | Выход p50 | p90 | p95 | Всего p50 | p90 | p95 | Сумма, ₽ | ₽/решённую |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in models:
        s = summary[model]
        q = s["quantiles"]
        row = [
            f"| {model} | {s['runs']} | {s['solved']} | {s['failed']} | {s['runs_with_retries']} |",
            f" {q['duration_s'][0.5]} | {q['duration_s'][0.9]} | {q['duration_s'][0.95]} |",
            f" {q['input_tokens'][0.5]} | {q['input_tokens'][0.9]} | {q['input_tokens'][0.95]} |",
            f" {q['output_tokens'][0.5]} | {q['output_tokens'][0.9]} | {q['output_tokens'][0.95]} |",
            f" {q['total_tokens'][0.5]} | {q['total_tokens'][0.9]} | {q['total_tokens'][0.95]} |",
            f" {s['total_cost_rub']} | {s['cost_per_solved_rub']} |",
        ]
        lines.append("".join(row))
    lines += ["", "## Причины нерешённых запусков", ""]
    for model in models:
        reasons = summary[model]["fail_reasons"]
        if reasons:
            lines.append(f"- {model}: " + ", ".join(f"{k} — {v}" for k, v in sorted(reasons.items())))
    (REPORT / "quantiles.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"usd_rub": USD_RUB, "models": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
