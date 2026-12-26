"""Пайплайн чекпоинта 3: контекст чекпоинта 2 + LLM через API-шлюз.

Один запуск = один кейс из tests/cases.json чекпоинта 2:
сборка контекста (checkpoint2.context.build_context) -> промпт ->
chat/completions шлюза (OpenAI-совместимый формат) -> проверка результата
по заранее заданным критериям -> строка журнала JSONL.

Секреты читаются из переменных окружения или .env в корне репозитория
(.env в .gitignore, в репозиторий не коммитить).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from checkpoint2.context import build_context, read_catalog, read_synonyms

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = ROOT / "checkpoint2" / "tests" / "cases.json"
DEFAULT_OUT = Path(__file__).resolve().parent / "report" / "runs.jsonl"

MODELS = [
    "claude-haiku-5-5",
    "gpt-6.1-terra",
    "google/gemini-4-hydrogen",
    "deepseek/deepseek-v4.1-flash",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

SYSTEM_PROMPT = """Ты — ассистент сотрудника рекрутингового агентства. По подтвержденным сведениям соискателя и подборке вакансий готовишь материалы, которыми сотрудник может воспользоваться сразу.

Отвечай СТРОГО одним JSON-объектом без текста вне JSON. Правила:
- Используй только сведения из переданного контекста. Ничего не выдумывай: неподтвержденные требования называй неподтвержденными.
- Никаких персональных данных (ФИО, телефон, почта) в ответе.
- Если статус needs_clarification: "type": "clarification", в "clarification_questions" задай вопросы только о недостающем (должность/направление или навыки), "vacancies": [], "cover_letter_draft": null.
- Если статус no_matches: "type": "no_matches", в "summary" объясни и порекомендуй смягчить фильтры или проверить источник, "vacancies": [], "cover_letter_draft": null.
- Если статус ok: "type": "shortlist", "vacancies" — по объекту на КАЖДУЮ вакансию из контекста с тем же "id": "fit_explanation" (почему вакансия подходит соискателю, опирайся на подтвержденные навыки, стаж и пожелания) и "concerns" (риски: неподтвержденные требования, недостаточный стаж). "cover_letter_draft" — короткий черновик сопроводительного письма для самой подходящей вакансии, только подтвержденные сведения.
- "summary" — краткий вывод для сотрудника (1-3 предложения). "notes" — что уточнить у соискателя (список строк, может быть пустым)."""

USER_TEMPLATE = """Статус подбора: {status}
Примечание: {note}

Подтвержденные сведения соискателя:
{candidate}

Подборка вакансий (контекст для анализа):
{vacancies}

Верни JSON по правилам."""


def load_env_file(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def build_user_prompt(context: dict) -> str:
    vacancies = context["vacancies"] or []
    return USER_TEMPLATE.format(
        status=context["status"],
        note=context.get("note", ""),
        candidate=json.dumps(context["candidate_context"], ensure_ascii=False, indent=1),
        vacancies=json.dumps(vacancies, ensure_ascii=False, indent=1),
    )


def extract_json(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                try:
                    data = json.loads(text[start:index + 1])
                except ValueError:
                    return None
                return data if isinstance(data, dict) else None
    return None


def check_solved(context_status: str, context_ids: set[str], data: dict | None) -> tuple[bool, str]:
    """Критерии решённости, заданные до прогона. Возвращает (solved, reason)."""
    if data is None:
        return False, "unparsed_json"
    kind = data.get("type")
    vacancies = data.get("vacancies") or []
    if context_status == "needs_clarification":
        if kind != "clarification":
            return False, "wrong_type"
        questions = data.get("clarification_questions")
        if not (isinstance(questions, list) and questions
                and all(isinstance(q, str) and q.strip() for q in questions)):
            return False, "no_questions"
        if vacancies:
            return False, "vacancies_not_empty"
        return True, ""
    if context_status == "no_matches":
        if kind != "no_matches":
            return False, "wrong_type"
        if vacancies:
            return False, "vacancies_not_empty"
        if not str(data.get("summary") or "").strip():
            return False, "empty_summary"
        return True, ""
    if kind != "shortlist":
        return False, "wrong_type"
    if not (isinstance(vacancies, list) and vacancies):
        return False, "no_vacancies"
    for item in vacancies:
        if not isinstance(item, dict):
            return False, "bad_vacancy_entry"
        if item.get("id") not in context_ids:
            return False, "unknown_vacancy_id"
        if not str(item.get("fit_explanation") or "").strip():
            return False, "empty_fit_explanation"
    if not str(data.get("cover_letter_draft") or "").strip():
        return False, "no_cover_letter"
    return True, ""


class GatewayClient:
    def __init__(self, base_url: str, api_key: str, max_tokens: int, retries: int = 3, timeout: int = 180):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.retries = retries
        self.timeout = timeout

    def complete(self, model: str, user_prompt: str) -> tuple[list[dict], str | None]:
        """Вернуть список попыток и итоговый текст. Попытка — dict с latency,
        http-статусом, usage и прочим; текст None при исчерпании попыток."""
        attempts = []
        text = None
        for number in range(1, self.retries + 1):
            attempt = {"n": number, "started_at": datetime.now(timezone.utc).isoformat()}
            t0 = time.perf_counter()
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": self.max_tokens,
            }
            request = urllib.request.Request(
                self.base_url + "/chat/completions",
                data=json.dumps(payload).encode(),
                headers={"Authorization": f"Bearer {self.api_key}",
                         "Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read())
                attempt["http_status"] = 200
                usage = body.get("usage") or {}
                attempt["usage"] = usage
                attempt["cost_usd"] = usage.get("cost")
                choice = (body.get("choices") or [{}])[0]
                attempt["finish_reason"] = choice.get("finish_reason")
                message = choice.get("message") or {}
                text = message.get("content") or ""
                attempt["output_chars"] = len(text)
            except urllib.error.HTTPError as exc:
                attempt["http_status"] = exc.code
                attempt["error"] = exc.read().decode(errors="replace")[:400]
                text = None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                attempt["http_status"] = None
                attempt["error"] = f"{type(exc).__name__}: {exc}"
                text = None
            attempt["latency_s"] = round(time.perf_counter() - t0, 3)
            attempts.append(attempt)
            if attempt["http_status"] == 200:
                return attempts, text
            if attempt["http_status"] not in (408, 409, 425, 429, 500, 502, 503, 504):
                return attempts, None
            time.sleep(3 * (4 ** (number - 1)))
        return attempts, None


_write_lock = threading.Lock()


def append_log(path: Path, record: dict) -> None:
    with _write_lock:
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_one(case: dict, model: str, client: GatewayClient, catalog: list[dict],
            synonyms: dict, log_path: Path) -> dict:
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    context = build_context(case["query"], catalog, 3, synonyms)
    user_prompt = build_user_prompt(context)
    attempts, text = client.complete(model, user_prompt)
    data = extract_json(text) if text is not None else None
    context_ids = {record["id"] for record in context["vacancies"]}
    solved, fail_reason = check_solved(context["status"], context_ids, data)

    def total(key: str) -> int:
        return sum((attempt.get("usage") or {}).get(key) or 0 for attempt in attempts)

    usage_total = total("total_tokens")
    prompt_total = total("prompt_tokens")
    completion_total = total("completion_tokens")
    reasoning_total = sum(
        ((attempt.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        for attempt in attempts
    )
    costs = [attempt.get("cost_usd") for attempt in attempts if attempt.get("cost_usd") is not None]
    record = {
        "case_id": case["id"],
        "model": model,
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "duration_s": round(time.perf_counter() - started, 3),
        "pipeline_status": context["status"],
        "expected_status": case["expected_status"],
        "solved": solved,
        "fail_reason": fail_reason,
        "n_attempts": len(attempts),
        "prompt_tokens": prompt_total,
        "completion_tokens": completion_total,
        "reasoning_tokens": reasoning_total,
        "total_tokens": usage_total,
        "cost_usd": round(sum(costs), 8) if costs else None,
        "output_chars": len(text) if text else 0,
        "output_excerpt": (text or "")[:300],
        "attempts": attempts,
    }
    append_log(log_path, record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=",".join(MODELS), help="Список моделей через запятую")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--limit", type=int, default=None, help="Ограничить число кейсов")
    parser.add_argument("--only-cases", default="", help="Только эти ID кейсов через запятую")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    args = parser.parse_args()

    load_env_file()
    base_url = args.base_url or os.environ.get("OPENAI_BASE_URL")
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    if not base_url or not api_key:
        print("Задайте OPENAI_BASE_URL и OPENAI_API_KEY в .env или окружении", file=sys.stderr)
        return 2

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if args.only_cases:
        wanted = set(args.only_cases.split(","))
        cases = [case for case in cases if case["id"] in wanted]
    if args.limit:
        cases = cases[: args.limit]
    models = [model.strip() for model in args.models.split(",") if model.strip()]

    catalog = read_catalog()
    synonyms = read_synonyms()
    client = GatewayClient(base_url, api_key, args.max_tokens, args.retries, args.timeout)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        args.out.unlink()

    total_start = time.perf_counter()
    jobs = [(case, model) for case in cases for model in models]
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, case, model, client, catalog, synonyms, args.out)
                   for case, model in jobs]
        for future in futures:
            record = future.result()
            done += 1
            print(f"[{done}/{len(jobs)}] {record['case_id']:4s} {record['model']:32s} "
                  f"status={record['pipeline_status']:19s} solved={record['solved']} "
                  f"{record['duration_s']:6.1f}s tok={record['total_tokens']} "
                  f"cost={record['cost_usd']}")
    print(f"\nГотово: {len(jobs)} запусков за {time.perf_counter() - total_start:.1f} c. Журнал: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
