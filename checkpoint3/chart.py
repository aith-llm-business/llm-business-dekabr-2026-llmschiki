"""График «полные расходы за месяц vs число решённых задач в месяц».

Линии моделей по API — переменные затраты (₽/решённую × объём).
Линии серверов — фиксированные затраты до предела мощности, далее обрыв.
Обе оси логарифмические: диапазон нагрузок 1..2 млн задач/мес.
Читает report/summary.json и report/server.json, пишет report/chart.svg.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

REPORT = Path(__file__).resolve().parent / "report"

W, H = 1000, 660
ML, MR, MT, MB = 95, 40, 40, 85
XMIN, XMAX = 1.0, 2_000_000.0
YMIN, YMAX = 0.001, 600_000.0

COLORS = {
    "claude-haiku-5-5": "#8e44ad",
    "gpt-6.1-terra": "#2980b9",
    "google/gemini-4-hydrogen": "#16a085",
    "deepseek/deepseek-v4.1-flash": "#e67e22",
    "openai/gpt-oss-120b": "#c0392b",
    "openai/gpt-oss-20b": "#b7950b",
    "server-20b": "#2c3e50",
    "server-120b": "#95a5a6",
}
NAMES = {
    "claude-haiku-5-5": "Claude Haiku 5.5 (API)",
    "gpt-6.1-terra": "GPT-6.1 Terra (API)",
    "google/gemini-4-hydrogen": "Gemini 4 Hydrogen (API)",
    "deepseek/deepseek-v4.1-flash": "DeepSeek V4.1 Flash (API)",
    "openai/gpt-oss-120b": "gpt-oss-120b (API)",
    "openai/gpt-oss-20b": "gpt-oss-20b (API)",
    "server-20b": "Сервер gpt-oss-20b (RTX 4090)",
    "server-120b": "Сервер gpt-oss-120b (PRO 6000)",
}


def px(x: float) -> float:
    return ML + (math.log10(x) - math.log10(XMIN)) / (math.log10(XMAX) - math.log10(XMIN)) * (W - ML - MR)


def py(y: float) -> float:
    return H - MB - (math.log10(y) - math.log10(YMIN)) / (math.log10(YMAX) - math.log10(YMIN)) * (H - MT - MB)


def fmt_x(x: float) -> str:
    if x < 1_000:
        return f"{x:.0f}"
    if x < 1_000_000:
        return f"{x / 1_000:.0f} тыс."
    return f"{x / 1_000_000:.1f} млн"


def fmt_y(y: float) -> str:
    if y < 1:
        return f"{y:.3f}".rstrip("0")
    if y < 1_000:
        return f"{y:.0f}"
    if y < 1_000_000:
        return f"{y / 1_000:.0f} тыс."
    return f"{y / 1_000_000:.1f} млн"


def main() -> None:
    summary = json.loads((REPORT / "summary.json").read_text(encoding="utf-8"))
    server = json.loads((REPORT / "server.json").read_text(encoding="utf-8"))
    svg: list[str] = []
    add = svg.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, sans-serif">')
    add(f'<rect width="{W}" height="{H}" fill="white"/>')
    add(f'<text x="{W/2}" y="24" text-anchor="middle" font-size="17" font-weight="bold">Полная стоимость за месяц vs число решённых задач в месяц (логарифмические шкалы)</text>')

    # Сетка и подписи
    for decade in range(int(math.log10(XMIN)), int(math.log10(XMAX)) + 1):
        for k in range(1, 10):
            x = k * 10 ** decade
            if XMIN <= x <= XMAX:
                major = k == 1
                add(f'<line x1="{px(x):.1f}" y1="{MT}" x2="{px(x):.1f}" y2="{H-MB}" stroke="#ddd" stroke-width="{1 if major else 0.4}"/>')
                if major:
                    add(f'<text x="{px(x):.1f}" y="{H-MB+18}" text-anchor="middle" font-size="12">{fmt_x(x)}</text>')
    for decade in range(int(math.log10(YMIN)), int(math.log10(YMAX)) + 1):
        for k in range(1, 10):
            y = k * 10 ** decade
            if YMIN <= y <= YMAX:
                major = k == 1
                add(f'<line x1="{ML}" y1="{py(y):.1f}" x2="{W-MR}" y2="{py(y):.1f}" stroke="#ddd" stroke-width="{1 if major else 0.4}"/>')
                if major:
                    add(f'<text x="{ML-8}" y="{py(y)+4:.1f}" text-anchor="end" font-size="12">{fmt_y(y)}</text>')

    add(f'<text x="{W/2}" y="{H-30}" text-anchor="middle" font-size="14">Решённых задач в месяц →</text>')
    add(f'<text x="18" y="{H/2}" text-anchor="middle" font-size="14" transform="rotate(-90 18 {H/2})">Расходы за месяц, руб. →</text>')

    # Ожидаемая нагрузка пилота
    pilot_load = 20
    add(f'<rect x="{px(5):.1f}" y="{MT}" width="{px(500)-px(5):.1f}" height="{H-MT-MB}" fill="#f5f5f5" opacity="0.7"/>')
    add(f'<line x1="{px(pilot_load):.1f}" y1="{MT}" x2="{px(pilot_load):.1f}" y2="{H-MB}" stroke="#888" stroke-dasharray="5,4"/>')
    add(f'<text x="{px(pilot_load)+6:.1f}" y="{MT+16}" font-size="12" fill="#555">нагрузка пилота ≈ 20/мес (допущение)</text>')

    # Линии API-моделей: y = c·x, обрезанные верхней границей графика
    for model, stats in summary["models"].items():
        c = stats["cost_per_solved_rub"]
        if not c:
            continue
        color = COLORS[model]
        x_start = max(XMIN, YMIN / c)
        x_end = min(XMAX, YMAX / c)
        add(f'<line x1="{px(x_start):.1f}" y1="{py(c * x_start):.1f}" x2="{px(x_end):.1f}" y2="{py(c * x_end):.1f}" stroke="{color}" stroke-width="2"/>')

    # Линии серверов: фикс до предела мощности, затем обрыв
    capacity_label_rows = (-8, -28)
    for key, srv, row in zip(("server-20b", "server-120b"), server["servers"], capacity_label_rows):
        fixed = srv["fixed_rub_per_month"]
        cap = srv["capacity_tasks_per_month"]
        color = COLORS[key]
        add(f'<line x1="{px(XMIN):.1f}" y1="{py(fixed):.1f}" x2="{px(cap):.1f}" y2="{py(fixed):.1f}" stroke="{color}" stroke-width="3.5"/>')
        add(f'<line x1="{px(cap):.1f}" y1="{py(fixed):.1f}" x2="{px(cap):.1f}" y2="{H-MB}" stroke="{color}" stroke-width="2" stroke-dasharray="6,4"/>')
        add(f'<text x="{px(cap)-6:.1f}" y="{H-MB+row}" text-anchor="end" font-size="12" fill="{color}">предел мощности ≈ {fmt_x(cap)}/мес</text>')
        # Точки пересечения с линиями API
        for model, stats in summary["models"].items():
            c = stats["cost_per_solved_rub"]
            if not c:
                continue
            x_star = fixed / c
            if XMIN <= x_star <= XMAX:
                add(f'<circle cx="{px(x_star):.1f}" cy="{py(fixed):.1f}" r="4" fill="white" stroke="{COLORS[model]}" stroke-width="2"/>')

    # Выноска с точками пересечения для сервера 20b
    srv20 = server["servers"][0]
    fixed20 = srv20["fixed_rub_per_month"]
    notes = [
        f"Пересечения с сервером gpt-oss-20b (фикс. ≈ {fmt_y(fixed20)} руб./мес):",
        "Gemini ≈ 21 тыс. · Terra ≈ 105 тыс. · Haiku ≈ 335 тыс. задач/мес",
        "DeepSeek ≈ 535 тыс. · gpt-oss-120b ≈ 550 тыс. · gpt-oss-20b ≈ 1,2 млн",
        "Пересечения правее предела мощности одним сервером недостижимы.",
    ]
    tx, ty = px(2), 130.0
    add(f'<rect x="{tx-10}" y="{ty-20}" width="390" height="{len(notes)*17+14}" fill="white" stroke="#bbb"/>')
    for i, line in enumerate(notes):
        add(f'<text x="{tx}" y="{ty + i * 17}" font-size="12" font-weight="{700 if i == 0 else 400}">{line}</text>')

    # Легенда
    lx, ly = W - MR - 330, MT + 24
    add(f'<rect x="{lx-12}" y="{ly-20}" width="345" height="{len(NAMES)*18+30}" fill="white" stroke="#bbb" opacity="0.95"/>')
    add(f'<text x="{lx}" y="{ly-4}" font-size="12" font-weight="bold">Линии (₽ за месяц)</text>')
    for i, key in enumerate(NAMES):
        y = ly + 14 + i * 18
        add(f'<line x1="{lx}" y1="{y}" x2="{lx+26}" y2="{y}" stroke="{COLORS[key]}" stroke-width="{3.5 if key.startswith("server") else 2}"/>')
        add(f'<text x="{lx+34}" y="{y+4}" font-size="12">{NAMES[key]}</text>')

    add("</svg>")
    (REPORT / "chart.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")
    print(f"График: {REPORT / 'chart.svg'}")


if __name__ == "__main__":
    main()
