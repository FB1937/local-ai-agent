import unittest

from answer_completeness import assess_answer_completeness


class AnswerCompletenessTests(unittest.TestCase):
    def test_venv_procedure_detects_all_required_steps_and_optional_deactivation(self):
        result = assess_answer_completeness(
            "Python의 가상환경 생성 및 사용 방법을 설명해 줘.",
            """
            python -m venv .venv
            .venv\\Scripts\\Activate.ps1
            python -m pip install requests
            deactivate
            """,
        )
        self.assertTrue(result["enabled"])
        self.assertEqual(result["profile"], "python_venv_procedure")
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["missing_steps"], [])
        self.assertTrue(all(step["covered"] for step in result["required_steps"]))
        self.assertTrue(result["optional_steps"][0]["covered"])

    def test_missing_activation_and_package_install_are_reported(self):
        result = assess_answer_completeness(
            "Python 가상환경을 생성하고 사용하는 방법을 알려줘.",
            "가상환경은 python -m venv .venv 명령으로 생성합니다.",
        )
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(
            [item["id"] for item in result["missing_steps"]],
            ["activate_environment", "install_package"],
        )

    def test_posix_activation_and_pip_install_are_detected(self):
        result = assess_answer_completeness(
            "Python virtual environment create and use guide",
            """
            python3 -m venv .venv
            source .venv/bin/activate
            pip install requests
            """,
        )
        self.assertEqual(result["status"], "complete")

    def test_non_venv_question_is_not_applicable(self):
        result = assess_answer_completeness(
            "Python 리스트와 튜플의 차이를 설명해 줘.",
            "리스트는 가변이고 튜플은 불변입니다.",
        )
        self.assertFalse(result["enabled"])
        self.assertEqual(result["status"], "not_applicable")
        self.assertEqual(result["required_steps"], [])

    def test_venv_concept_question_without_procedure_intent_is_not_applicable(self):
        result = assess_answer_completeness(
            "Python 가상환경이 필요한 이유를 설명해 줘.",
            "프로젝트별 의존성을 분리하기 위해 사용합니다.",
        )
        self.assertEqual(result["status"], "not_applicable")


if __name__ == "__main__":
    unittest.main()
