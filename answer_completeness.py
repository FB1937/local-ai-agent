"""Deterministic, advisory checks for whether an answer covers requested steps.

This first M4.4 slice intentionally supports only Python virtual-environment
procedures. It reports omissions; it never blocks, rewrites, or certifies an
answer.
"""
from __future__ import annotations

import re


_VENV_TOPIC_RE = re.compile(r"(가상\s*환경|virtual\s*environment|\bvenv\b)", re.I)
_PROCEDURE_INTENT_RE = re.compile(
    r"(생성|만들|설정|사용\s*방법|활성화|activate|create|set\s*up|how\s+to)",
    re.I,
)
_CREATE_RE = re.compile(
    r"(?:\bpython(?:\d+(?:\.\d+)*)?|\bpy)\s+-m\s+venv\b",
    re.I,
)
_ACTIVATE_RE = re.compile(
    r"(?:Scripts[\\/]Activate\.ps1|Scripts[\\/]activate\.bat|"
    r"bin/activate|bin\\activate|activate\.(?:ps1|bat|fish|csh))",
    re.I,
)
_INSTALL_RE = re.compile(
    r"(?:\bpython(?:\d+(?:\.\d+)*)?\s+-m\s+pip\s+install\b|"
    r"\bpip\s+install\b)",
    re.I,
)
_DEACTIVATE_RE = re.compile(r"\bdeactivate\b", re.I)


def assess_answer_completeness(question: str, answer: str) -> dict:
    """Return advisory procedure coverage for supported question patterns."""
    question = str(question or "")
    answer = str(answer or "")
    if not (_VENV_TOPIC_RE.search(question) and _PROCEDURE_INTENT_RE.search(question)):
        return {
            "enabled": False,
            "profile": None,
            "status": "not_applicable",
            "required_steps": [],
            "missing_steps": [],
            "optional_steps": [],
            "note": "현재 지원하는 절차 유형에 해당하지 않습니다.",
        }

    checks = [
        ("create_environment", "가상환경 생성", _CREATE_RE.search(answer)),
        ("activate_environment", "가상환경 활성화", _ACTIVATE_RE.search(answer)),
        ("install_package", "가상환경에 패키지 설치", _INSTALL_RE.search(answer)),
    ]
    optional = [
        ("deactivate_environment", "가상환경 종료", _DEACTIVATE_RE.search(answer)),
    ]
    required_steps = [
        {"id": step_id, "label": label, "covered": bool(match)}
        for step_id, label, match in checks
    ]
    optional_steps = [
        {"id": step_id, "label": label, "covered": bool(match)}
        for step_id, label, match in optional
    ]
    missing_steps = [
        {"id": item["id"], "label": item["label"]}
        for item in required_steps if not item["covered"]
    ]
    return {
        "enabled": True,
        "profile": "python_venv_procedure",
        "status": "incomplete" if missing_steps else "complete",
        "required_steps": required_steps,
        "missing_steps": missing_steps,
        "optional_steps": optional_steps,
        "note": (
            "요청된 가상환경 절차의 일부 단계가 답변에서 감지되지 않았습니다."
            if missing_steps else
            "지원하는 가상환경 절차 단계가 답변에서 감지됐습니다. 의미적 정확성 검증은 아닙니다."
        ),
    }
