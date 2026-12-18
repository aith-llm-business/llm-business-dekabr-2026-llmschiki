"""Локальный поиск вакансий и сборка контекста. Без вызовов LLM."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

CATALOG = Path(__file__).resolve().parent / "data" / "vacancies.json"
FORMATS = {"офис", "гибрид", "удаленно"}
REQUEST_KEYS = {"role", "skills", "companies", "city", "work_format", "experience_years"}


def normalized(value: str) -> str:
    return " ".join(value.casefold().replace("ё", "е").split())


def tokens(value: str) -> list[str]:
    return re.findall(r"[\w+#]+", normalized(value))


def phrase_in(phrase: str, text: str) -> bool:
    needle, haystack = tokens(phrase), tokens(text)
    return bool(needle) and any(
        haystack[i:i + len(needle)] == needle
        for i in range(len(haystack) - len(needle) + 1)
    )


def read_catalog(path: Path = CATALOG) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        catalog = json.load(file)
    if not isinstance(catalog, list):
        raise ValueError("Каталог должен быть списком записей")
    seen = set()
    for item in catalog:
        required = {"id", "title", "direction", "company", "city", "work_format",
                    "required_skills", "min_years", "description", "status", "source"}
        if not isinstance(item, dict) or not required <= item.keys():
            raise ValueError("Неполная запись вакансии")
        if not all(isinstance(item[key], str) and item[key].strip() for key in
                   ("id", "title", "direction", "company", "city", "description", "source")):
            raise ValueError("Некорректные текстовые поля каталога")
        if item["id"] in seen:
            raise ValueError("Дублирующийся ID вакансии")
        seen.add(item["id"])
        if item["status"] not in {"open", "closed"} or item["work_format"] not in FORMATS:
            raise ValueError("Некорректный статус или формат работы")
        if not isinstance(item["required_skills"], list) or not all(
            isinstance(s, str) and s.strip() for s in item["required_skills"]
        ):
            raise ValueError("Некорректный список навыков")
        years = item["min_years"]
        if isinstance(years, bool) or not isinstance(years, (int, float)) or not math.isfinite(years) or years < 0:
            raise ValueError("Некорректное требование к опыту")
    return catalog


def validate_request(raw: dict) -> dict:
    if not isinstance(raw, dict) or raw.keys() - REQUEST_KEYS:
        raise ValueError("Допустимы только структурированные поля заявки; персональные данные не принимаются")

    def optional_string(key: str) -> str:
        value = raw.get(key, "")
        if not isinstance(value, str):
            raise ValueError(f"{key}: ожидается строка")
        return value.strip()

    def strings(key: str) -> list[str]:
        value = raw.get(key, [])
        if not isinstance(value, list) or any(not isinstance(s, str) for s in value):
            raise ValueError(f"{key}: ожидается список строк")
        return list(dict.fromkeys(normalized(s) for s in value if s.strip()))

    years = raw.get("experience_years")
    if years is not None and (
        isinstance(years, bool) or not isinstance(years, (int, float))
        or not math.isfinite(years) or years < 0
    ):
        raise ValueError("experience_years: ожидается неотрицательное число или null")

    work_format = normalized(optional_string("work_format"))
    if work_format and work_format not in FORMATS:
        raise ValueError("work_format: офис, гибрид или удаленно")

    return {
        "role": optional_string("role"),
        "skills": strings("skills"),
        "companies": strings("companies"),
        "city": optional_string("city"),
        "work_format": work_format,
        "experience_years": years,
    }


def build_context(raw: dict, catalog: list[dict], k: int = 3) -> dict:
    """Вернуть до k релевантных записей и подтвержденные входные сведения.

    Статусы: ok, no_matches, needs_clarification. Ошибки формата — ValueError.
    Каталог должен быть предварительно прочитан read_catalog().
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k должен быть положительным целым числом")
    query = validate_request(raw)
    response = {"status": "", "candidate_context": query, "vacancies": [], "note": ""}
    if not tokens(query["role"]) and not query["skills"]:
        response.update(
            status="needs_clarification",
            note="Уточните желаемую должность, направление или подтвержденные навыки.",
        )
        return response

    ranked = []
    for vacancy in catalog:
        if vacancy["status"] != "open":
            continue
        if query["companies"] and normalized(vacancy["company"]) not in query["companies"]:
            continue
        if query["city"] and normalized(vacancy["city"]) != normalized(query["city"]):
            continue
        if query["work_format"] and vacancy["work_format"] != query["work_format"]:
            continue
        title_match = phrase_in(query["role"], vacancy["title"])
        direction_match = phrase_in(query["role"], vacancy["direction"])
        required = {normalized(skill) for skill in vacancy["required_skills"]}
        matched = set(query["skills"]) & required
        if tokens(query["role"]):
            if not (title_match or direction_match):
                continue
        elif not matched:
            continue
        coverage = len(matched) / len(required) if required else 0
        years = query["experience_years"]
        experience = "unknown" if years is None else (
            "meets_minimum" if years >= vacancy["min_years"] else "below_minimum"
        )
        score = 4 * title_match + 2 * direction_match + 3 * coverage
        if experience == "meets_minimum":
            score += 0.5
        record = {
            **vacancy,
            "matched_skills": sorted(matched),
            "unconfirmed_skills": sorted(required - matched),
            "experience_evidence": experience,
            "title_match": title_match,
            "direction_match": direction_match,
            "score": round(score, 4),
        }
        ranked.append((score, vacancy["id"], record))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    response["vacancies"] = [record for _, _, record in ranked[:k]]
    if ranked:
        response.update(status="ok", note="Контекст для анализа, не заключение о пригодности соискателя.")
    else:
        response.update(status="no_matches", note="В локальном каталоге нет совпадений. Уточните запрос или источник.")
    return response


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path, required=True, help="Путь к JSON-запросу")
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    try:
        raw = json.loads(args.query.read_text(encoding="utf-8"))
        response = build_context(raw, read_catalog(args.catalog), args.k)
        print(json.dumps(response, ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
