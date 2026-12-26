"""Экономика собственного сервера для open-source модели пайплайна.

Считает капекс, месячные фиксированные затраты и ёмкость сервера под
gpt-oss-20b (одна RTX 4090 24 ГБ) и gpt-oss-120b (80+ ГБ GPU) по данным
замера пайплайна (медианные токены на задачу) и опубликованным скоростям
инференса. Источники и допущения — в README чекпоинта 3.

Читает checkpoint3/report/summary.json, пишет checkpoint3/report/server.json.
"""
from __future__ import annotations

import json
from pathlib import Path

REPORT = Path(__file__).resolve().parent / "report"
USD_RUB = 81.9040  # ЦБ РФ, 26.12.2026

# --- Общие допущения эксплуатации ---
WORK_HOURS_PER_DAY = 12       # рабочие часы агентства с нагрузкой
WORK_DAYS_PER_MONTH = 22
AMORTIZATION_MONTHS = 36      # срок службы сервера
UTILIZATION_FACTOR = 0.6      # неудачные попытки, пики, технические паузы
MAINTENANCE_RATE_PER_YEAR = 0.05  # обслуживание: 5% капекса в год

# --- Конфигурация A: gpt-oss-20b на одной б/у RTX 4090 24 ГБ ---
SERVER_20B = {
    "name": "Сервер gpt-oss-20b: 1× RTX 4090 24GB",
    "capex_rub": {
        "GPU RTX 4090 24GB (б/у, Avito)": 160_000,  # допущение: 140-180 тыс.
        "Платформа: CPU, плата, 64GB RAM, NVMe": 80_000,
        "Блок питания 1600W": 30_000,
        "Корпус": 15_000,
    },
    "colocation_rub_per_month": 6_500 + 3_000,  # 1U/30ТБ + ~300Вт сверх 400Вт
    "decode_tokens_per_s": 196,   # Devforth, gpt-oss-20b на RTX 4090
    "prefill_tokens_per_s": 2_000,  # оценка для MoE 3.6B active, допущение
    "overhead_s": 1.0,
    "concurrency": 4,             # пакетирование vLLM, пиковая нагрузка
}

# --- Конфигурация B: gpt-oss-120b на RTX PRO 6000 96GB ---
SERVER_120B = {
    "name": "Сервер gpt-oss-120b: 1× RTX PRO 6000 96GB",
    "capex_rub": {
        "GPU RTX PRO 6000 Blackwell 96GB": 2_399_990,  # Regard, 16.11.2026
        "Платформа: CPU, плата, 128GB RAM, NVMe": 120_000,
        "БП 2000W + корпус": 60_000,
    },
    "colocation_rub_per_month": 6_500 + 8_000,  # ~800Вт суммарно
    "decode_tokens_per_s": 120,   # оценка: single-user ~390 tok/s на H100, 4090-class медленнее
    "prefill_tokens_per_s": 1_500,
    "overhead_s": 1.0,
    "concurrency": 4,
}


def capacity_and_costs(server: dict, median_in_tokens: int, median_out_tokens: int) -> dict:
    capex = sum(server["capex_rub"].values())
    amortization = capex / AMORTIZATION_MONTHS
    maintenance = capex * MAINTENANCE_RATE_PER_YEAR / 12
    fixed = amortization + maintenance + server["colocation_rub_per_month"]
    task_seconds = (median_in_tokens / server["prefill_tokens_per_s"]
                    + median_out_tokens / server["decode_tokens_per_s"]
                    + server["overhead_s"])
    seconds_per_month = WORK_HOURS_PER_DAY * 3600 * WORK_DAYS_PER_MONTH
    capacity = int(seconds_per_month * server["concurrency"] / task_seconds * UTILIZATION_FACTOR)
    return {
        "name": server["name"],
        "capex_rub": capex,
        "capex_breakdown_rub": server["capex_rub"],
        "amortization_rub_per_month": round(amortization),
        "maintenance_rub_per_month": round(maintenance),
        "colocation_rub_per_month": server["colocation_rub_per_month"],
        "fixed_rub_per_month": round(fixed),
        "variable_rub_per_task": 0.0,
        "task_seconds_estimate": round(task_seconds, 1),
        "capacity_tasks_per_month": capacity,
        "capacity_notes": "конкурентность {} × {} раб.ч/мес, коэффициент утилизации {}".format(
            server["concurrency"], WORK_HOURS_PER_DAY * WORK_DAYS_PER_MONTH, UTILIZATION_FACTOR),
    }


def main() -> None:
    summary = json.loads((REPORT / "summary.json").read_text(encoding="utf-8"))
    q = summary["models"]["openai/gpt-oss-20b"]["quantiles"]
    median_in = q["input_tokens"]["0.5"]
    median_out = q["output_tokens"]["0.5"]
    result = {
        "usd_rub": USD_RUB,
        "assumptions": {
            "work_hours_per_day": WORK_HOURS_PER_DAY,
            "work_days_per_month": WORK_DAYS_PER_MONTH,
            "amortization_months": AMORTIZATION_MONTHS,
            "utilization_factor": UTILIZATION_FACTOR,
            "maintenance_rate_per_year": MAINTENANCE_RATE_PER_YEAR,
            "median_task_tokens": {"input": median_in, "output": median_out},
        },
        "servers": [
            capacity_and_costs(SERVER_20B, median_in, median_out),
            capacity_and_costs(SERVER_120B, median_in, median_out),
        ],
    }
    (REPORT / "server.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
