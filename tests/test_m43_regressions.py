import json
import unittest
from unittest.mock import Mock

from claim_analysis import (
    Claim, ClaimAnalysisResult, ClaimEvidenceLink, EvidencePassage,
    extract_cited_claims,
)
from claim_normalization import normalize_claim_analysis
from evidence_reasoner import reason_claim_evidence
from semantic_claim_synthesis import synthesize_claim_evidence_semantically


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        return None

    def json(self):
        return {"message": {"content": self.content}}


class M43RegressionTests(unittest.TestCase):
    def test_bold_numbered_heading_is_not_split_at_ordinal_period(self):
        answer = (
            "**1. 개념과 배경**\n"
            "Python 가상환경은 프로젝트별 패키지를 분리합니다. [S1]"
        )
        claims = extract_cited_claims(answer)

        self.assertEqual(len(claims), 2)
        self.assertEqual(claims[0].text, "**1. 개념과 배경**")
        self.assertEqual(claims[1].text, "Python 가상환경은 프로젝트별 패키지를 분리합니다. [S1]")

        normalized, _, _, excluded = normalize_claim_analysis(
            ClaimAnalysisResult(claims=claims)
        )
        self.assertEqual([claim.claim_id for claim in normalized.claims], ["C2"])
        self.assertEqual(excluded[0]["reason"], "markdown_heading")

    def test_numbered_bold_factual_sentence_is_preserved(self):
        claims = extract_cited_claims(
            "1. Python 3.15.2 was released on 2026-10-09. [S1]"
        )
        normalized, _, _, excluded = normalize_claim_analysis(
            ClaimAnalysisResult(claims=claims)
        )
        self.assertEqual(len(normalized.claims), 1)
        self.assertEqual(excluded, [])

    def test_compound_claim_is_flagged_without_rewriting_original_text(self):
        sentence = (
            "생성 시에는 실행한 Python 버전을 기반으로 환경을 구축하고, "
            "활성화 후에는 해당 환경의 패키지를 사용합니다."
        )
        claims = extract_cited_claims(sentence)

        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].text, sentence)
        self.assertEqual(claims[0].atomicity, "compound")
        self.assertIn("korean_clause_link", claims[0].atomicity_markers)

    def test_compound_pairwise_support_requires_joint_entailment(self):
        analysis = ClaimAnalysisResult(
            claims=[Claim(
                claim_id="C1",
                text="Python venv는 버전 권장 사항과 현재 공식 문서의 사용 방법을 모두 설명한다.",
                atomicity="compound",
            )],
            passages=[
                EvidencePassage(
                    evidence_id="E1", source_id="S1", source_group="python-docs",
                    text="The use of venv is now recommended for creating virtual environments.",
                    location="recommendation",
                ),
                EvidencePassage(
                    evidence_id="E2", source_id="S1", source_group="python-docs",
                    text="The venv module supports creating lightweight virtual environments.",
                    location="overview",
                ),
            ],
            links=[
                ClaimEvidenceLink(claim_id="C1", evidence_id="E1", relation="supports"),
                ClaimEvidenceLink(claim_id="C1", evidence_id="E2", relation="insufficient"),
            ],
        )
        request = Mock(return_value=FakeResponse(json.dumps({
            "relation": "insufficient",
            "evidence_ids": ["E1", "E2"],
            "reason": "두 구절을 함께 보아도 복합 주장의 모든 요소를 입증하지 못합니다.",
        }, ensure_ascii=False)))

        report, diagnostics = synthesize_claim_evidence_semantically(
            analysis,
            request_fn=request,
            allow_same_source_joint_entailment=True,
        )

        self.assertEqual(report.claims[0].status, "insufficient")
        self.assertIn("공동 함의", report.claims[0].reason)
        self.assertEqual(diagnostics.assessed_count, 1)
        self.assertEqual(diagnostics.unassessed_count, 0)
        self.assertEqual(request.call_count, 1)

    def test_same_source_distinct_passages_can_jointly_entail_when_opted_in(self):
        analysis = ClaimAnalysisResult(
            claims=[Claim(
                claim_id="C1",
                text="Python 3.12 가상환경은 실행한 인터프리터 버전을 사용하고 생성 후 활성화할 수 있다.",
                atomicity="compound",
            )],
            passages=[
                EvidencePassage(
                    evidence_id="E1", source_id="S1", source_group="python-docs",
                    text="python3.12 -m venv creates an environment using Python 3.12.",
                    location="section:create",
                ),
                EvidencePassage(
                    evidence_id="E2", source_id="S1", source_group="python-docs",
                    text="Once created, you may activate the virtual environment.",
                    location="section:activate",
                ),
            ],
            links=[
                ClaimEvidenceLink(claim_id="C1", evidence_id="E1", relation="insufficient"),
                ClaimEvidenceLink(claim_id="C1", evidence_id="E2", relation="insufficient"),
            ],
        )
        request = Mock(side_effect=[
            FakeResponse(json.dumps({
                "relation": "supports",
                "evidence_ids": ["E1", "E2"],
                "reason": "서로 다른 두 구절의 명시적 내용을 결합하면 복합 주장을 지지합니다.",
            }, ensure_ascii=False)),
            FakeResponse(json.dumps({"reason_relation": "supports"})),
        ])

        report, diagnostics = synthesize_claim_evidence_semantically(
            analysis,
            request_fn=request,
            allow_same_source_joint_entailment=True,
        )

        self.assertEqual(report.claims[0].status, "supported")
        self.assertEqual(report.claims[0].joint_supporting_evidence_ids, ["E1", "E2"])
        self.assertEqual(report.claims[0].independent_support_group_count, 0)
        self.assertEqual(report.claims[0].source_lineage_status, "single_source_group")
        self.assertEqual(diagnostics.same_source_joint_count, 1)
        self.assertEqual(diagnostics.assessed_count, 1)

    def test_same_source_joint_entailment_remains_disabled_by_default(self):
        analysis = ClaimAnalysisResult(
            claims=[Claim(claim_id="C1", text="두 전제를 결합해야 하는 주장")],
            passages=[
                EvidencePassage(
                    evidence_id="E1", source_id="S1", source_group="same-doc",
                    text="첫 번째 전제", location="p1",
                ),
                EvidencePassage(
                    evidence_id="E2", source_id="S1", source_group="same-doc",
                    text="두 번째 전제", location="p2",
                ),
            ],
            links=[
                ClaimEvidenceLink(claim_id="C1", evidence_id="E1", relation="insufficient"),
                ClaimEvidenceLink(claim_id="C1", evidence_id="E2", relation="insufficient"),
            ],
        )
        request = Mock()

        report, diagnostics = synthesize_claim_evidence_semantically(
            analysis, request_fn=request
        )

        request.assert_not_called()
        self.assertEqual(report.claims[0].status, "insufficient")
        self.assertEqual(diagnostics.skipped_count, 1)
        self.assertEqual(diagnostics.same_source_joint_count, 0)


    def test_same_source_joint_opt_in_does_not_apply_to_non_compound_claims(self):
        analysis = ClaimAnalysisResult(
            claims=[Claim(claim_id="C1", text="단일 주장", atomicity="atomic")],
            passages=[
                EvidencePassage(
                    evidence_id="E1", source_id="S1", source_group="same-doc",
                    text="첫 번째 구절", location="p1",
                ),
                EvidencePassage(
                    evidence_id="E2", source_id="S1", source_group="same-doc",
                    text="두 번째 구절", location="p2",
                ),
            ],
            links=[
                ClaimEvidenceLink(claim_id="C1", evidence_id="E1", relation="insufficient"),
                ClaimEvidenceLink(claim_id="C1", evidence_id="E2", relation="insufficient"),
            ],
        )
        request = Mock()

        report, diagnostics = synthesize_claim_evidence_semantically(
            analysis, request_fn=request, allow_same_source_joint_entailment=True
        )

        request.assert_not_called()
        self.assertEqual(report.claims[0].status, "insufficient")
        self.assertEqual(diagnostics.skipped_count, 1)
        self.assertEqual(diagnostics.same_source_joint_count, 0)


    def test_same_source_joint_rejects_obviously_truncated_fragments(self):
        analysis = ClaimAnalysisResult(
            claims=[Claim(claim_id="C1", text="venv uses the invoked Python version and can be activated.", atomicity="compound")],
            passages=[
                EvidencePassage(evidence_id="E1", source_id="S1", source_group="same-doc", text="venv will install the Python version from which", location="p1"),
                EvidencePassage(evidence_id="E2", source_id="S1", source_group="same-doc", text="For instance, executing the command with python3.12 will install", location="p2"),
            ],
            links=[ClaimEvidenceLink(claim_id="C1", evidence_id="E1", relation="insufficient"), ClaimEvidenceLink(claim_id="C1", evidence_id="E2", relation="insufficient")],
        )
        request = Mock()
        report, diagnostics = synthesize_claim_evidence_semantically(analysis, request_fn=request, allow_same_source_joint_entailment=True)
        request.assert_not_called()
        self.assertEqual(report.claims[0].status, "insufficient")
        self.assertEqual(diagnostics.skipped_count, 1)
        self.assertEqual(diagnostics.same_source_joint_count, 0)

    def test_historical_pyvenv_recommendation_does_not_contradict_venv_since_35(self):
        analysis = ClaimAnalysisResult(
            claims=[Claim(claim_id="C1", text="Python 공식 문서는 Python 3.5부터 venv 사용을 권장합니다.")],
            passages=[EvidencePassage(
                evidence_id="E1", source_id="S1", source_type="official",
                text="pyvenv was the recommended tool for creating virtual environments. Deprecated since version 3.6, removed in version 3.8; it was replaced in 3.5 by executing venv directly.",
                location="history",
            )],
            links=[ClaimEvidenceLink(claim_id="C1", evidence_id="E1")],
        )
        request = Mock(return_value=FakeResponse(json.dumps({
            "relation": "contradicts", "reason": "pyvenv was recommended, not venv."
        })))
        result = reason_claim_evidence(analysis, request_fn=request)
        self.assertEqual(result.links[0].relation, "insufficient")
        self.assertIn("시간 범위 불일치", result.links[0].reason)

    def test_nonofficial_source_cannot_contradict_official_scope_claim(self):
        analysis = ClaimAnalysisResult(
            claims=[Claim(claim_id="C1", text="Python 공식 문서는 가상환경 생성 명령을 권장합니다.")],
            passages=[EvidencePassage(evidence_id="E1", source_id="S1", source_type="other", text="Create your first virtual environment using this command.", location="guide")],
            links=[ClaimEvidenceLink(claim_id="C1", evidence_id="E1")],
        )
        request = Mock(return_value=FakeResponse(json.dumps({"relation": "contradicts", "reason": "비공식 가이드에 명령 예시가 있습니다."}, ensure_ascii=False)))
        report = reason_claim_evidence(analysis, request_fn=request)
        self.assertEqual(report.links[0].relation, "insufficient")
        self.assertIn("출처 범위 불일치", report.links[0].reason)
        prompt = request.call_args.kwargs["json"]["messages"][1]["content"]
        self.assertIn('"source_type": "other"', prompt)


if __name__ == "__main__":
    unittest.main()
