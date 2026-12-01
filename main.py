"""CLI entry point for the six-stage Local AI Agent."""
from agent import LocalAIAgent


def main():
    agent = LocalAIAgent()
    print("=" * 64)
    print("                 LOCAL AI AGENT")
    print("       Six-stage pipeline | Qwen 3.5 9B + SearXNG")
    print("=" * 64)

    while True:
        try:
            raw_question = input("\n질문을 입력하세요 (종료: exit): ")
        except (EOFError, KeyboardInterrupt):
            print("\nAI Agent를 종료합니다.")
            break

        if raw_question.strip().lower() == "exit":
            print("AI Agent를 종료합니다.")
            break
        if not raw_question.strip():
            continue

        try:
            result = agent.run(raw_question)
        except (TypeError, ValueError) as exc:
            print(f"[입력 처리 오류] {exc}")
            continue

        task = result["task"]
        decision = result["route_decision"]
        execution = result["execution"]
        response = result["response"]
        generation = response["generation"]
        validation = response["validation"]

        print("\n[① Input Processing]")
        print("입력 정규화 완료")
        print("\n[② Context Understanding]")
        print(
            "이전 대화 문맥: "
            + ("사용" if result["stages"]["context_understanding"]["prior_turns"] else "없음")
        )
        print("\n[③ Intent & Task Classification]")
        print(f"Intent: {task['intent']} | Domain: {task['domain']}")
        print(f"Tasks: {', '.join(task['task_types'])}")
        print(f"최신 정보 필요: {'예' if task['freshness_required'] else '아니오'}")
        print(f"예상 도구: {', '.join(task['tool_candidates']) or '없음'}")

        print("\n[④ Planning & Routing]")
        print(f"선택 경로: {decision['route']}")
        print(f"판단 이유: {decision.get('reason', '')}")
        if decision.get("fast_path"):
            print("분류 방식: 규칙 기반 빠른 경로 (확률 점수가 아닙니다)")
        else:
            print(f"분류 확신도(모델 자체 평가): {decision.get('confidence', 0):.2f}")
        if decision.get("fallback"):
            print("[안내] 라우터 오류로 안전 검색 경로를 사용합니다.")
        elif decision.get("overridden"):
            print("[안내] 안전 규칙이 모델의 초기 판단을 보정했습니다.")
        print(f"실행 단계: {len(result['plan']['steps'])}개")

        print("\n[⑤ Execution]")
        print(f"실행 상태: {execution['status']}")
        if execution.get("attempts"):
            for index, attempt in enumerate(execution["attempts"], 1):
                assessment = attempt.get("assessment", {})
                print(
                    f"검색 시도 {index}: {attempt.get('count', 0)}개 / "
                    f"{assessment.get('reason', '')}"
                )
                if attempt.get("error"):
                    print(f"검색 오류: {attempt['error']}")
        assessment = execution.get("assessment", {})
        if decision["route"] in {"SEARCH", "HYBRID"}:
            extraction = execution.get("page_extraction", {})
            print(
                "[원문 추출] "
                f"시도 {extraction.get('attempted_count', 0)}개 / "
                f"성공 {extraction.get('extracted_count', 0)}개"
            )
            if extraction.get("errors"):
                for error in extraction["errors"]:
                    print(f"  추출 오류: {error}")
            print(
                "[근거 요약] "
                f"관련 결과 {assessment.get('usable_count', 0)}개 / "
                f"공식 출처 {assessment.get('official_count', 0)}개 / "
                f"기업 공식 출처 {assessment.get('company_official_count', 0)}개 / "
                f"고객 사례 후보 {assessment.get('company_case_signal_count', 0)}개 / "
                f"날짜 확인 {assessment.get('dated_count', 0)}개"
            )
            if not assessment.get("sufficient", False):
                print("[주의] 검색 근거가 충분하지 않을 수 있습니다: "
                      + assessment.get("reason", "사유 미상"))

        print("\n[⑥ Response Generation]")
        print("=" * 64)
        print("AI 답변")
        print("=" * 64)
        print(response["display_answer"])

        completeness = response.get("answer_completeness", {})
        if completeness.get("enabled"):
            print("\\n[답변 완성도 진단] " + completeness.get("status", "unknown"))
            for step in completeness.get("required_steps", []):
                state = "확인" if step.get("covered") else "누락"
                print(f"  - {step.get('label')}: {state}")
            for step in completeness.get("optional_steps", []):
                state = "확인" if step.get("covered") else "미포함(선택)"
                print(f"  - {step.get('label')}: {state}")
            if completeness.get("note"):
                print("  " + completeness["note"])

        results = execution.get("results", [])
        if results:
            print("\n[참고 자료]")
            for item in results:
                print(
                    f"{item.get('source_id', '')}. "
                    f"[{item.get('source_type', 'other')}] {item.get('title', '')}"
                )
                print(f"   {item.get('url', '')}")
                if item.get("published"):
                    print(f"   게시일: {item['published']}")

        print("\n[실행 시간]")
        for stage, seconds in result["timings"].items():
            print(f"- {stage}: {seconds:.2f}초")
        print(f"- 생성 재시도: {generation.get('retry_count', 0)}회")
        for attempt in generation.get("attempts", []):
            print(
                f"  시도 {attempt.get('attempt')}: "
                f"content {attempt.get('content_characters', 0)}자 / "
                f"thinking {attempt.get('thinking_characters', 0)}자 / "
                f"입력 토큰 {attempt.get('prompt_eval_count')} / "
                f"출력 토큰 {attempt.get('eval_count')} "
                f"(thinking token {attempt.get('thinking_token_count')}) / "
                f"프롬프트 {attempt.get('prompt_characters')}자 "
                f"(system {attempt.get('system_prompt_characters')}자, "
                f"user {attempt.get('user_prompt_characters')}자) / "
                f"num_predict {attempt.get('num_predict')} / "
                f"종료 {attempt.get('done_reason')}"
            )
        if generation.get("eval_count") and generation.get("eval_duration_seconds"):
            speed = generation["eval_count"] / generation["eval_duration_seconds"]
            print(f"- 생성 속도: {speed:.2f} tokens/s")
        print(f"- 인용/핵심 주장 검사: {'통과' if validation['valid'] else '경고'}")
        if validation.get("evidence_warnings"):
            print(f"- 근거 범위 경고: {len(validation['evidence_warnings'])}건")
        claim_checks = validation.get("claim_checks", [])
        if claim_checks:
            for check in claim_checks:
                print(
                    f"  - {check.get('claim_type')}: {check.get('status')} / "
                    f"{check.get('reason')}"
                )
        semantic = response.get("semantic_verification", {})
        print(
            "- 기존 의미 검토 프로토타입: "
            f"{'활성' if semantic.get('enabled') else '비활성'}"
        )
        if semantic.get("note"):
            print(f"  상태: {semantic['note']}")
        for check in semantic.get("checks", []):
            print(
                f"  - {check.get('model_assessment')} → {check.get('status')}: "
                f"{check.get('claim')}"
            )

        # M3 claim/evidence grounding is a separate reviewer. The legacy
        # semantic reviewer is intentionally disabled while M3 is active.
        m3 = response.get("claim_evidence_review", {})
        m3_status = m3.get("status", "not_reported")
        print(f"- M3 Claim/Evidence 검토: {m3_status}")
        if m3.get("note"):
            print(f"  상태: {m3['note']}")
        if m3.get("error"):
            print(f"  오류: {m3['error']}")
        if m3.get("claim_count") is not None:
            print(
                f"  Claim: {m3.get('claim_count', 0)}개 / "
                f"차단 {m3.get('blocking_claim_count', 0)}개 / "
                f"근거 부족 {m3.get('insufficient_claim_count', 0)}개 / "
                f"미평가 {m3.get('unassessed_claim_count', 0)}개"
            )
        for stage_name in ("pairwise", "semantic"):
            metrics = m3.get(stage_name, {})
            if metrics:
                print(
                    f"  {stage_name}: 평가 {metrics.get('assessed_count', 0)} / "
                    f"미평가 {metrics.get('unassessed_count', 0)} / "
                    f"건너뜀 {metrics.get('skipped_count', 0)}"
                )
                if stage_name == "pairwise":
                    print(
                        f"    예산 배정: {metrics.get('selected_link_count', 0)} / "
                        f"{metrics.get('available_link_count', 0)}개 연결, "
                        f"예산 초과 {metrics.get('budget_skipped_count', 0)}개"
                    )
                if stage_name == "semantic" and metrics.get("same_source_joint_count"):
                    print(
                        f"    동일 출처 내 복수 구절 결합 판정: "
                        f"{metrics.get('same_source_joint_count', 0)}개 "
                        "(독립 출처 교차 검증과 별도)"
                    )
        retrieval = m3.get("retrieval", {})
        if retrieval:
            print(
                "  [근거 검색 진단] "
                f"Claim {retrieval.get('claim_count', 0)}개 / "
                f"인용 포함 {retrieval.get('claims_with_citations', 0)}개 / "
                f"근거 구절 {retrieval.get('passage_count', 0)}개 / "
                f"Claim-Evidence 연결 {retrieval.get('claim_evidence_link_count', 0)}개"
            )
            if retrieval.get("excluded_claims"):
                print(f"    구조/안내 문장 제외: {retrieval.get('excluded_claim_count', 0)}개")
                for excluded in retrieval["excluded_claims"]:
                    print(
                        f"      {excluded.get('claim_id')}: "
                        f"{excluded.get('reason')} / {excluded.get('text', '')[:180]}"
                    )
            if retrieval.get("claims_without_citations"):
                print("    인용 없는 Claim: " + ", ".join(retrieval["claims_without_citations"]))
            if retrieval.get("claims_without_evidence"):
                print("    근거 없는 Claim: " + ", ".join(retrieval["claims_without_evidence"]))
            if retrieval.get("unmapped_source_ids"):
                print("    찾지 못한 출처 ID: " + ", ".join(retrieval["unmapped_source_ids"]))
            for item in retrieval.get("claims", []):
                print(
                    f"    {item.get('claim_id')}: 인용 {','.join(item.get('cited_source_ids', [])) or '없음'} / "
                    f"구절 {item.get('passage_count', 0)} / 연결 {item.get('linked_passage_count', 0)} / "
                    f"검색 방식 {','.join(item.get('retrieval_methods', [])) or '없음'}"
                )
                atomicity = item.get("atomicity")
                markers = item.get("atomicity_markers", [])
                if atomicity:
                    print(
                        f"      Claim 구조: {atomicity}"
                        + (f" / 표식 {','.join(markers)}" if markers else "")
                    )
                claim_text = " ".join(str(item.get("text", "")).split())
                if claim_text:
                    print(f"      주장: {claim_text[:320]}")
                for evidence in item.get("evidence", []):
                    evidence_text = " ".join(str(evidence.get("text", "")).split())
                    reason_text = " ".join(str(evidence.get("reason", "")).split())
                    print(
                        f"      {evidence.get('evidence_id')} / {evidence.get('source_id')} / "
                        f"{evidence.get('relation') or '미평가'} / "
                        f"{evidence.get('retrieval_method') or 'unknown'}"
                    )
                    print(f"        근거: {evidence_text[:360]}")
                    if reason_text:
                        print(f"        판정 사유: {reason_text[:240]}")
            for source in retrieval.get("sources", []):
                print(
                    f"    출처 {source.get('source_id')}: 추출 상태 {source.get('extraction_status')} / "
                    f"추출 텍스트 {source.get('extracted_text_chars', 0)}자 / "
                    f"본문 {source.get('content_chars', 0)}자 / "
                    f"사용 본문 {source.get('body_chars_used', 0)}자 ({source.get('body_source')})"
                )
        for stage_name, seconds in m3.get("timings_seconds", {}).items():
            print(f"  {stage_name}: {seconds:.2f}초")
        if m3.get("total_seconds") is not None:
            print(f"  M3 전체 소요: {m3['total_seconds']:.2f}초")
        for claim in m3.get("claims", []):
            print(
                f"  - {claim.get('claim_id')}: {claim.get('status')} / "
                f"{claim.get('reason', '')}"
            )
        print("- 검토 결과는 자동 사실 인증이 아닙니다.")


if __name__ == "__main__":
    main()
