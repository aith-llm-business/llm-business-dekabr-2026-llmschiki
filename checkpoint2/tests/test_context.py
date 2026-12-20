"""Проверки контракта и защитных ограничений; отдельно от замера retrieval."""
import json
import tempfile
import unittest
from pathlib import Path

from checkpoint2.context import build_context, read_catalog, read_synonyms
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
        self.assertEqual(result["vacancies"][0]["score"], 0.0)

    def test_below_minimum_experience_is_visible(self):
        result = build_context({"role": "рекрутер", "experience_years": 0}, self.catalog)
        self.assertEqual(result["vacancies"][0]["experience_evidence"], "below_minimum")
        self.assertEqual(result["vacancies"][0]["score"], 0.0)
        enough = build_context({"role": "рекрутер", "experience_years": 5}, self.catalog)
        self.assertEqual(enough["vacancies"][0]["experience_evidence"], "meets_minimum")
        self.assertEqual(enough["vacancies"][0]["score"], 0.5)

    def test_scoring_formula(self):
        skills = ["Jira", "Scrum", "планирование"]
        by_direction = build_context({"role": "управление проектами", "skills": skills,
                                      "experience_years": 2, "companies": ["Альта Лаб"]},
                                     self.catalog)
        v = by_direction["vacancies"][0]
        self.assertEqual(v["id"], "V001")
        self.assertTrue(v["direction_match"])
        self.assertFalse(v["title_match"])
        self.assertEqual(v["score"], 4.5)
        by_title = build_context({"role": "менеджер проектов", "skills": skills,
                                  "experience_years": 2, "companies": ["Альта Лаб"]},
                                 self.catalog)
        self.assertFalse(by_title["vacancies"][0]["direction_match"])
        self.assertEqual(by_title["vacancies"][0]["score"], 3.5)

    def test_skill_synonyms_expand_matching(self):
        q = {"role": "менеджер проектов", "companies": ["Орион Тех"],
             "skills": ["скрам", "джира"]}
        result = build_context(q, self.catalog)
        v = result["vacancies"][0]
        self.assertEqual(v["id"], "V005")
        self.assertEqual(v["matched_skills"], ["scrum"])
        self.assertEqual(set(v["unconfirmed_skills"]), {"планирование", "риски"})

    def test_skill_synonyms_not_invented(self):
        q = {"role": "менеджер проектов", "companies": ["Орион Тех"], "skills": ["питон"]}
        result = build_context(q, self.catalog)
        v = result["vacancies"][0]
        self.assertEqual(v["id"], "V005")
        self.assertEqual(v["matched_skills"], [])
        self.assertEqual(set(v["unconfirmed_skills"]), {"scrum", "планирование", "риски"})

    def test_read_synonyms_validation(self):
        index = read_synonyms()
        self.assertEqual(index["скрам"], "scrum")
        self.assertEqual(index["scrum"], "scrum")
        self.assertEqual(index["jira software"], "jira")
        with tempfile.TemporaryDirectory() as path:
            location = Path(path) / "skill_synonyms.json"
            location.write_text('{"scrum": ["скрам"], "kanban": ["скрам"]}',
                                encoding="utf-8")
            with self.assertRaises(ValueError):
                read_synonyms(location)
            location.write_text('{"scrum": "скрам"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_synonyms(location)

    def test_normalization_and_duplicates(self):
        q = {"role": "  МЕНЕДЖЕР   ПРОЕКТОВ", "skills": ["JIRA", "jira"]}
        result = build_context(q, self.catalog)
        self.assertEqual(result["candidate_context"]["skills"], ["jira"])
        self.assertTrue(result["vacancies"])

    def test_deterministic_ties_and_expansion(self):
        q = {"role": "менеджер проектов"}
        a = build_context(q, self.catalog, 2)
        b = build_context(q, list(reversed(self.catalog)), 2)
        self.assertEqual(a, b)
        # Четыре открытые позиции с одинаковым баллом; K=2 меньше полосы
        # ничьих, поэтому возвращаются все, в порядке ID.
        self.assertEqual([v["id"] for v in a["vacancies"]], ["V001", "V002", "V003", "V005"])
        self.assertTrue(all(v["score"] == a["vacancies"][0]["score"] for v in a["vacancies"]))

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
        for row in result["cases"]:
            self.assertEqual(len(row["actual_ids"]), len(set(row["actual_ids"])))
            if row["expected_ids"]:
                self.assertTrue(row["actual_ids"])
            else:
                self.assertEqual(row["actual_ids"], [])
        self.assertEqual(result["summary"]["negative_correct"], result["summary"]["negative_cases"])


if __name__ == "__main__":
    unittest.main()
