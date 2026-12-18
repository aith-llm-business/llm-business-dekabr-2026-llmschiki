"""Проверки контракта и защитных ограничений; отдельно от замера retrieval."""
import json
import tempfile
import unittest
from pathlib import Path

from checkpoint2.context import build_context, read_catalog
from checkpoint2.evaluate import CASES, evaluate


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = read_catalog()

    def test_context_contains_source_and_grounded_evidence(self):
        result = build_context({"role": "менеджер проектов", "skills": ["Jira"],
                                "companies": ["Альта Лаб"]}, self.catalog)
        self.assertEqual(result["status"], "ok")
        self.assertEqual([v["id"] for v in result["vacancies"]], ["V001"])
        v = result["vacancies"][0]
        self.assertEqual(v["source"], "fixture://checkpoint2/data/vacancies.json#V001")
        self.assertEqual(v["matched_skills"], ["jira"])
        self.assertEqual(set(v["unconfirmed_skills"]), {"scrum", "планирование"})
        self.assertEqual(v["experience_evidence"], "unknown")
        self.assertTrue(v["description"])

    def test_closed_vacancy_excluded(self):
        result = build_context({"role": "менеджер проектов"}, self.catalog, 100)
        self.assertNotIn("V029", [v["id"] for v in result["vacancies"]])

    def test_hard_filters(self):
        result = build_context({"role": "аналитика данных", "city": "Москва",
                                "work_format": "удалённо", "companies": ["Векторика"]}, self.catalog)
        self.assertEqual([v["id"] for v in result["vacancies"]], ["V011"])

    def test_missing_role_and_skills(self):
        result = build_context({"city": "Москва"}, self.catalog)
        self.assertEqual(result["status"], "needs_clarification")
        self.assertEqual(result["vacancies"], [])

    def test_no_matching_data(self):
        result = build_context({"role": "врач"}, self.catalog)
        self.assertEqual(result["status"], "no_matches")
        self.assertEqual(result["vacancies"], [])

    def test_empty_catalog(self):
        result = build_context({"role": "аналитик"}, [])
        self.assertEqual(result["status"], "no_matches")

    def test_unknown_experience_not_invented(self):
        result = build_context({"role": "рекрутер"}, self.catalog)
        self.assertIsNone(result["candidate_context"]["experience_years"])
        self.assertEqual(result["vacancies"][0]["experience_evidence"], "unknown")

    def test_below_minimum_experience_is_visible(self):
        result = build_context({"role": "рекрутер", "experience_years": 0}, self.catalog)
        self.assertEqual(result["vacancies"][0]["experience_evidence"], "below_minimum")

    def test_normalization_and_duplicates(self):
        q = {"role": "  МЕНЕДЖЕР   ПРОЕКТОВ", "skills": ["JIRA", "jira"]}
        result = build_context(q, self.catalog)
        self.assertEqual(result["candidate_context"]["skills"], ["jira"])
        self.assertTrue(result["vacancies"])

    def test_deterministic_ties_and_limit(self):
        q = {"role": "менеджер проектов"}
        a = build_context(q, self.catalog, 2)
        b = build_context(q, list(reversed(self.catalog)), 2)
        self.assertEqual(a, b)
        self.assertEqual(len(a["vacancies"]), 2)

    def test_unknown_fields_not_accepted(self):
        with self.assertRaises(ValueError):
            build_context({"role": "рекрутер", "phone": "test"}, self.catalog)

    def test_invalid_request_validation(self):
        for q in [{"skills": "SQL"}, {"experience_years": -1},
                  {"experience_years": True}, {"work_format": "неизвестно"}, []]:
            with self.subTest(query=q), self.assertRaises(ValueError):
                build_context(q, self.catalog)
        with self.assertRaises(ValueError):
            build_context({"role": "рекрутер"}, self.catalog, 0)

    def test_unavailable_or_malformed_catalog(self):
        with tempfile.TemporaryDirectory() as path:
            location = Path(path) / "vacancies.json"
            with self.assertRaises(OSError):
                read_catalog(location)
            location.write_text('{"invalid": true}', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_catalog(location)

    def test_evaluation_contract(self):
        cases = json.loads(CASES.read_text(encoding="utf-8"))
        result = evaluate(cases, self.catalog, 3)
        self.assertEqual(len(result["cases"]), len(cases))
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        self.assertTrue(all(len(r["actual_ids"]) <= 3 for r in result["cases"]))
        self.assertEqual(result["summary"]["negative_correct"], result["summary"]["negative_cases"])


if __name__ == "__main__":
    unittest.main()
