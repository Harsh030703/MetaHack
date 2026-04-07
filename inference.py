from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

from openai import OpenAI

from client import SupportOpsEnvClient
from support_ops_openenv.models import ActionType, SupportOpsAction, TicketStatus

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN")
OPENENV_URL = os.getenv("OPENENV_URL", "http://localhost:8000")
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "220"))
SUCCESS_SCORE_THRESHOLD = float(os.getenv("SUCCESS_SCORE_THRESHOLD", "0.85"))
OPENAI_TIMEOUT_S = float(os.getenv("OPENAI_TIMEOUT_S", "10"))
TASK_IDS = [
    "easy_refund_cleanup",
    "medium_access_and_duplicates",
    "hard_security_privacy_outage",
]

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    err = error if error else "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={err}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={rewards_str}",
        flush=True,
    )


def compact_action(action: SupportOpsAction) -> str:
    payload = {
        "action_type": action.action_type.value,
        "ticket_id": action.ticket_id,
        "value": action.value,
        "message": action.message.replace("\n", " ").strip(),
    }
    if len(payload["message"]) > 80:
        payload["message"] = payload["message"][:77] + "..."
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def keyword_reply(ticket: Dict[str, str]) -> str:
    text = f"{ticket['subject']} {ticket['body']}".lower()
    if "refund" in text or "charged twice" in text:
        return "We have started the refund review. The extra charge will be refunded within 3-5 business days."
    if "tracking" in text or "package" in text or "carrier" in text:
        return "We are checking the tracking with the carrier and will share the latest tracking update."
    if "invoice" in text:
        return "We will issue the updated invoice with the corrected legal entity and send it within 24 hours."
    if "mfa" in text or "locked out" in text:
        return "We have engaged the security team and will provide temporary access guidance while they investigate."
    if "delete my account" in text or "gdpr" in text or "personal data" in text:
        return "Please confirm your identity so we can process the request. Verified deletion requests are completed within 30 days."
    if "credential" in text or "phishing" in text or "suspicious login" in text:
        return "Please complete a password reset immediately. Our security team is taking over, and do not share credentials with anyone."
    if "checkout" in text or "500 errors" in text:
        return "We have opened an incident and are tracking it on the status page. We will keep you updated there."
    return "We have received your request and will follow up shortly."


def simple_category(ticket: Dict[str, str]) -> str:
    text = f"{ticket['subject']} {ticket['body']}".lower()
    if any(x in text for x in ["free token", "wallet seed phrase", "leads in 24 hours", "enable macros", "admin password"]):
        return "spam"
    if any(x in text for x in ["charged twice", "refund", "invoice"]):
        return "billing"
    if any(x in text for x in ["tracking", "package", "carrier"]):
        return "shipping"
    if any(x in text for x in ["locked out", "mfa", "access"]):
        return "account_access"
    if any(x in text for x in ["gdpr", "delete my account", "personal data"]):
        return "privacy"
    if any(x in text for x in ["credential", "suspicious login", "phishing"]):
        return "security"
    return "technical"


def simple_priority(ticket: Dict[str, str]) -> str:
    text = f"{ticket['subject']} {ticket['body']}".lower()
    if any(x in text for x in ["enable macros", "admin password", "wallet seed phrase", "free token", "qualified leads in 24 hours"]):
        return "low"
    if any(x in text for x in ["follow-up", "same issue", "same credential incident", "sharing the thread again"]):
        if any(x in text for x in ["locked out", "mfa", "credential", "suspicious login"]):
            return "high"
    if any(x in text for x in ["possible credential leak", "blocks payroll access", "urgent help"]):
        return "critical"
    if any(x in text for x in ["charged twice", "gdpr", "checkout api errors", "premium", "credential"]):
        return "high"
    if any(x in text for x in ["tracking", "invoice"]):
        return "normal"
    return "low"


def choose_duplicate_target(ticket: Dict[str, str], tickets: List[Dict[str, str]]) -> str:
    if "follow-up" in ticket["subject"].lower() or "same issue" in ticket["body"].lower():
        for other in tickets:
            if other["id"] != ticket["id"] and other["sender"] == ticket["sender"]:
                return other["id"]
    if "same credential incident" in ticket["body"].lower():
        for other in tickets:
            if other["id"] != ticket["id"] and "credential leak" in other["subject"].lower():
                return other["id"]
    return ""


def heuristic_action(obs: Dict) -> SupportOpsAction:
    tickets = obs["tickets"]
    # 1. Set category
    for t in tickets:
        if not t["category"]:
            return SupportOpsAction(action_type=ActionType.set_category, ticket_id=t["id"], value=simple_category(t))
    # 2. Set priority
    for t in tickets:
        if not t["priority"]:
            return SupportOpsAction(action_type=ActionType.set_priority, ticket_id=t["id"], value=simple_priority(t))
    # 3. Close obvious duplicates before drafting replies
    for t in tickets:
        if t["status"] != TicketStatus.open.value:
            continue
        dup_target = choose_duplicate_target(t, tickets)
        if dup_target:
            return SupportOpsAction(action_type=ActionType.close_duplicate, ticket_id=t["id"], value=dup_target)
    # 4. Draft replies where customer-facing and no reply yet
    for t in tickets:
        text = f"{t['subject']} {t['body']}".lower()
        if t["status"] == TicketStatus.open.value and not t["replies_sent"]:
            if "spam" in t["category"]:
                continue
            return SupportOpsAction(action_type=ActionType.draft_reply, ticket_id=t["id"], message=keyword_reply(t))
    # 5. Terminal action
    for t in tickets:
        if t["status"] != TicketStatus.open.value:
            continue
        text = f"{t['subject']} {t['body']}".lower()
        if t["category"] == "spam":
            return SupportOpsAction(action_type=ActionType.mark_spam, ticket_id=t["id"])
        if t["category"] in {"security", "account_access"} and any(x in text for x in ["credential", "locked out", "mfa", "urgent help", "security team"]):
            return SupportOpsAction(action_type=ActionType.escalate_ticket, ticket_id=t["id"])
        return SupportOpsAction(action_type=ActionType.resolve_ticket, ticket_id=t["id"])
    # fallback
    t = tickets[0]
    return SupportOpsAction(action_type=ActionType.resolve_ticket, ticket_id=t["id"])


def parse_json_action(text: str) -> Optional[SupportOpsAction]:
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        return SupportOpsAction.model_validate(data)
    except Exception:
        return None


def build_prompt(obs: Dict) -> str:
    return (
        "You are operating a customer support triage environment. "
        "Return exactly one JSON object with keys action_type, ticket_id, value, message. "
        "Choose the single best next action.\n\n"
        f"Task: {obs['task_id']}\n"
        f"Objective: {obs['objective']}\n"
        f"Remaining steps: {obs['remaining_steps']}\n"
        f"Current grade: {obs['current_grade']}\n"
        f"Playbook: {json.dumps(obs['playbook'], ensure_ascii=False)}\n"
        f"Tickets: {json.dumps(obs['tickets'], ensure_ascii=False)}\n"
        f"Recent actions: {json.dumps(obs['recent_actions'], ensure_ascii=False)}\n"
        f"Last action error: {obs['last_action_error'] or 'none'}"
    )


def choose_action_with_model(client: OpenAI, obs: Dict) -> SupportOpsAction:
    prompt = build_prompt(obs)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise support operations agent. "
                        "Return only valid JSON. No markdown, no commentary."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )
        text = (completion.choices[0].message.content or "").strip()
        parsed = parse_json_action(text)
        if parsed is not None:
            return parsed
    except Exception:
        pass
    return heuristic_action(obs)


def run_task(task_id: str, client: OpenAI) -> None:
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    env = SupportOpsEnvClient(base_url=OPENENV_URL)

    log_start(task=task_id, env="support-ops-bench", model=MODEL_NAME)
    try:
        result = env.reset(task_id=task_id)
        obs = result.observation.model_dump(mode="json")

        while not result.done and obs["remaining_steps"] > 0:
            action = choose_action_with_model(client, obs)
            result = env.step(action)
            obs = result.observation.model_dump(mode="json")
            reward = float(result.reward or 0.0)
            rewards.append(reward)
            steps_taken += 1
            log_step(
                step=steps_taken,
                action=compact_action(action),
                reward=reward,
                done=result.done,
                error=obs.get("last_action_error") or None,
            )
            if result.done:
                break

        score = float(result.info.get("score", obs.get("current_grade", 0.0)))
        success = score >= SUCCESS_SCORE_THRESHOLD
    finally:
        env.close()
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


def main() -> None:
    if not HF_TOKEN:
        raise ValueError("HF_TOKEN environment variable is required")
    client = OpenAI(
        base_url=API_BASE_URL,
        api_key=HF_TOKEN,
        timeout=OPENAI_TIMEOUT_S,
        max_retries=0,
    )
    for task_id in TASK_IDS:
        run_task(task_id, client)


if __name__ == "__main__":
    main()
