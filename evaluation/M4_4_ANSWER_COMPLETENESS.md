# M4.4 — Answer completeness diagnostics

## Status

Initial implementation is on branch `feat/m4-4-answer-completeness`, stacked on `feat/m4-3-atomic-claim-joint-evidence`. This is an advisory diagnostic slice, not a blocking validator.

## Motivation

The 2026-12-01 Windows/Ollama live run for the Python virtual-environment question retrieved the official `venv` documentation and tutorial, but the generated answer did not provide the requested practical usage sequence. It mentioned environment creation but omitted activation and package installation commands. This is a response-requirement coverage problem, distinct from Claim–Evidence entailment.

## Initial scope

Support only questions that mention a Python virtual environment (`가상환경`, `virtual environment`, or `venv`) and express procedural intent (creation, setup, activation, or how-to).

Required coverage signals:

1. Create environment: `python -m venv`, versioned `pythonX.Y -m venv`, or `py -m venv`.
2. Activate environment: common Windows PowerShell/batch or POSIX shell activation paths.
3. Install a package in the environment: `python -m pip install` or `pip install`.

Optional coverage signal:

- Deactivate environment: `deactivate`.

The checker is deterministic and lexical. It reports whether recognizable command patterns appear; it does not establish that commands are correct for the user's OS, that they execute successfully, or that the answer is semantically complete.

## Safety and integration

- No extra LLM call.
- No external dependency.
- No answer rewrite, automatic retry, block, or change to the answer stored in conversation context.
- Unsupported question types return `not_applicable`.
- Supported questions return `complete` or `incomplete` plus per-step diagnostics.
- The CLI prints the diagnostics after the answer so live runs expose omitted procedure steps.
- The result is explicitly advisory and must not be represented as a truth or semantic verification result.

## Tests

`tests/test_answer_completeness.py` covers:
- Complete Windows venv sequence including optional deactivation.
- Missing activation and package-install steps.
- POSIX activation syntax.
- Non-venv questions.
- Concept-only venv questions without procedural intent.

Run:

```bash
python -m unittest tests.test_answer_completeness -v
python -m unittest discover -s tests -v
```

## Known limitations / next work

- Pattern-based detection may miss alternative but valid commands and may produce false positives when commands appear in a negated or warning context.
- Current checker is limited to Python `venv`; it does not cover other procedural domains.
- The first slice does not yet extract arbitrary user requirements or assess answer-level citation coverage.
- Do not make this blocking until false-positive/false-negative behavior is evaluated on a broader manually labelled set.


## Generation truncation investigation (2026-12-01)

A user-run HYBRID request ended with `done_reason=length` on both attempts. The first attempt used the model-default thinking mode; the retry disabled thinking and reduced answer scope, but retained the same `num_predict` value. The retry still ended after a short visible answer.

The generator already captured Ollama's `prompt_eval_count` and optional `thinking_eval_count` in attempt metadata, but the CLI did not print them. Therefore the live logs could not distinguish output-token exhaustion from a prompt/context-window constraint.

A follow-up diagnostic change exposes:
- Ollama-reported prompt token count (`prompt_eval_count`).
- Output/thinking token counts.
- System, user, and combined prompt character counts (rough size indicators only).
- Existing `num_predict` and `done_reason` values.

No token budget, context size, retry policy, model options, or answer-generation behavior is changed by this instrumentation. The next local run should also inspect `ollama ps` (loaded context length) and compare it with `prompt_eval_count`. Do not increase `num_predict` or force `num_ctx` until these measurements identify the limiting resource.
