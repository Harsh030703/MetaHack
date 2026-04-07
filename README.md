---
title: Support Ops Bench
emoji: 📨
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
license: mit
tags:
  - openenv
  - docker
  - fastapi
  - customer-support
  - benchmark
---

# Support Ops Bench

Support Ops Bench is a real-world OpenEnv environment for customer support operations. The agent works through an inbox of realistic tickets and must triage, prioritize, reply, escalate, resolve, mark spam, and close duplicates correctly.

This benchmark is designed for agent training and evaluation on work humans actually do in support, trust and safety, and incident operations. It is not a game or toy environment.

## Motivation

Most agent benchmarks stop at question answering or single-shot reasoning. Real support work is multi-step and stateful:

- the agent updates structured records over time
- partial progress matters
- incorrect actions can be destructive
- final quality depends on both workflow execution and customer communication

Support Ops Bench gives dense step rewards plus deterministic end grading so it is usable for both RL and offline benchmarking.

## Tasks

The environment ships with three deterministic tasks with increasing difficulty.

| Task ID | Difficulty | Scenario | Max Steps |
|---|---|---|---:|
| `easy_refund_cleanup` | easy | Refund request, shipping update, spam cleanup | 12 |
| `medium_access_and_duplicates` | medium | Access incident, duplicate follow-up, billing correction, spam | 16 |
| `hard_security_privacy_outage` | hard | Security incident, GDPR deletion, duplicate thread, premium outage, phishing | 20 |

Each task has a clearly defined objective and a deterministic grader with scores in `[0.0, 1.0]`.

## Action Space

The action model is `SupportOpsAction` in `support_ops_openenv/models.py`.

| Field | Type | Meaning |
|---|---|---|
| `action_type` | enum | `set_category`, `set_priority`, `draft_reply`, `resolve_ticket`, `escalate_ticket`, `mark_spam`, `close_duplicate` |
| `ticket_id` | string | Target ticket ID |
| `value` | string | Category, priority, or original ticket ID for duplicate closure |
| `message` | string | Customer-facing reply text for `draft_reply` |

## Observation Space

The observation model is `SupportOpsObservation` in `support_ops_openenv/models.py`.

Each observation includes:

- `task_id`, `difficulty`, and `objective`
- `playbook` instructions visible to the agent
- `remaining_steps`
- `current_grade` in `[0, 1]`
- mutable ticket state for the inbox
- `last_action_error`
- typed reward details in `last_reward`
- recent action history

## State Space

The public state model is `SupportOpsPublicState` in `support_ops_openenv/models.py`.

It contains the externally visible episode state, including:

- visible ticket state
- reward history
- action history
- step count, episode status, and current grade

Ground-truth grading data remains internal to the environment and is not exposed via `/state`.

## Reward Function

The reward function provides dense feedback during the whole trajectory.

Each step combines:

- normalized grader improvement
- local bonuses for correct category, priority, reply, and terminal actions
- penalties for invalid or destructive actions
- penalties for repeated action loops
- a small per-step efficiency penalty

Episodes also end when all tickets have terminal states, which avoids pointless extra steps after the queue has been fully processed.

## Deterministic Graders

Every task has a deterministic grader in `support_ops_openenv/graders.py`.

Per-ticket grading checks:

- correct category
- correct priority
- correct terminal status
- duplicate linkage when required
- reply keyword coverage
- banned reply content when relevant

The final task score is the weighted aggregate of ticket-level scores and is always in `[0.0, 1.0]`.

## OpenEnv Interface

The environment implementation in `support_ops_openenv/env.py` follows the expected pattern:

- `reset(...) -> SupportOpsObservation`
- `step(action) -> (SupportOpsObservation, reward, done, info)`
- `state() -> SupportOpsState`

The HTTP server in `server/app.py` exposes:

- `POST /reset`
- `POST /step`
- `GET /state`
- `GET /health`
- `GET /metadata`
- `GET /schema`

Project metadata lives in `openenv.yaml`.

## Project Layout

```text
support_ops_openenv/
|-- .dockerignore
|-- .env.example
|-- .gitignore
|-- Dockerfile
|-- LICENSE
|-- README.md
|-- client.py
|-- inference.py
|-- openenv.yaml
|-- pyproject.toml
|-- pytest.ini
|-- requirements.txt
|-- uv.lock
|-- scripts/
|   `-- validate-submission.sh
|-- server/
|   |-- __init__.py
|   `-- app.py
|-- support_ops_openenv/
|   |-- __init__.py
|   |-- env.py
|   |-- graders.py
|   |-- models.py
|   |-- rewards.py
|   `-- tasks.py
`-- tests/
    |-- conftest.py
    `-- test_env.py
```

## Setup

Install locally:

```bash
pip install -e .[dev]
```

Run the API locally:

```bash
python -m server.app
```

Quick checks:

```bash
curl -X POST http://localhost:8000/reset -H "Content-Type: application/json" -d '{}'
curl http://localhost:8000/health
curl http://localhost:8000/schema
```

## Validation

Run tests:

```bash
pytest -q
```

Run the OpenEnv validator:

```bash
openenv validate
```

## Docker

Build:

```bash
docker build -t support-ops-bench .
```

Run:

```bash
docker run -p 8000:8000 support-ops-bench
```

## Hugging Face Spaces

This repository is prepared for a Docker Space.

Recommended Space settings:

- SDK: `Docker`
- App port: `8000`
- Tag: `openenv`

The Space should expose `POST /reset` and remain in the `Running` state before submission.

## Baseline Inference

The root-level `inference.py`:

- reads `API_BASE_URL` with a default
- reads `MODEL_NAME` with a default
- requires `HF_TOKEN`
- uses the OpenAI Python client for LLM calls
- emits strict `[START]`, `[STEP]`, and `[END]` logs

Required environment variables:

```bash
export API_BASE_URL="https://router.huggingface.co/v1"
export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"
export HF_TOKEN="hf_your_token_here"
export OPENENV_URL="http://localhost:8000"
export LOCAL_IMAGE_NAME=""
export OPENAI_TIMEOUT_S="10"
```

Run it with:

```bash
python inference.py
```

## Baseline Scores

Using the bundled deterministic fallback policy in `inference.py`, the current baseline scores are:

| Task ID | Score |
|---|---:|
| `easy_refund_cleanup` | `1.00` |
| `medium_access_and_duplicates` | `1.00` |
| `hard_security_privacy_outage` | `1.00` |

These values are reproducible because the tasks and graders are deterministic.
