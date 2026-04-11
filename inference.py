#!/usr/bin/env python3
"""
Email Triage Environment - OpenEnv Inference Script
"""

import os
import sys
import json
import textwrap
from typing import List, Optional

# Try to install openai if not available
try:
    from openai import OpenAI
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "openai>=1.0.0"])
    from openai import OpenAI

# Import environment
from environment.email_env import EmailTriageEnv
from environment.models import Action

# ============================================
# Read environment variables (provided by OpenEnv)
# ============================================
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-3.5-turbo")
API_KEY = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("HF_TOKEN")

if not API_KEY:
    print("ERROR: No API key found. Set API_KEY, OPENAI_API_KEY, or HF_TOKEN", file=sys.stderr)
    sys.exit(1)

# Initialize OpenAI client
client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

# ============================================
# Configuration
# ============================================
TASKS = {
    "easy": {"task_type": "easy", "num_emails": 3, "max_steps": 30},
    "medium": {"task_type": "medium", "num_emails": 4, "max_steps": 40},
    "hard": {"task_type": "hard", "num_emails": 4, "max_steps": 50}
}

SYSTEM_PROMPT = textwrap.dedent("""
You are an AI customer support agent managing an email inbox.
Available actions: draft_response, set_priority, mark_resolved, escalate, request_info.
Respond with JSON only.
Example: {"action_type": "mark_resolved", "email_id": "email_0"}
""").strip()

# ============================================
# Logging functions
# ============================================
def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error_val}", flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)

# ============================================
# LLM Interaction
# ============================================
def get_llm_action(obs, task_name: str, step: int, max_steps: int) -> Action:
    """Call LLM API to get action"""
    
    # Build prompt
    emails_str = ""
    for i, email in enumerate(obs.current_queue[:3]):
        emails_str += f"Email {i+1}: {email.subject} - {email.body[:100]}...\n"
    
    user_prompt = textwrap.dedent(f"""
    Task: {task_name}
    Step: {step}/{max_steps}
    Unread: {obs.unread_count}
    Urgent: {obs.urgent_count}
    
    Emails:
    {emails_str}
    
    Choose action. Respond with JSON only.
    """).strip()
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
            max_tokens=150
        )
        
        result = response.choices[0].message.content.strip()
        
        # Parse JSON response
        if result.startswith("```json"):
            result = result[7:]
        if result.startswith("```"):
            result = result[3:]
        if result.endswith("```"):
            result = result[:-3]
        
        action_data = json.loads(result)
        
        return Action(
            action_type=action_data.get("action_type", "mark_resolved"),
            email_id=action_data.get("email_id", "email_0"),
            content=action_data.get("content"),
            priority=action_data.get("priority"),
            category=action_data.get("category")
        )
        
    except Exception as e:
        print(f"[DEBUG] API error: {e}", flush=True)
        return Action(action_type="mark_resolved", email_id="email_0")

# ============================================
# Main execution
# ============================================
def main():
    for task_name, config in TASKS.items():
        log_start(task=task_name, env="email-triage-env", model=MODEL_NAME)
        
        env = EmailTriageEnv({"task_type": config["task_type"], "num_emails": config["num_emails"]})
        obs = env.reset()
        rewards = []
        steps_taken = 0
        done = False
        max_steps = config["max_steps"]
        
        for step in range(1, max_steps + 1):
            if done:
                break
            
            # Get action from LLM API
            action = get_llm_action(obs, task_name, step, max_steps)
            
            # Take step
            obs, reward, done, _ = env.step(action)
            rewards.append(reward.value)
            steps_taken = step
            
            log_step(
                step=step,
                action=f"{action.action_type}('{action.email_id}')",
                reward=reward.value,
                done=done,
                error=None
            )
            
            if done:
                break
        
        score = sum(rewards) / max_steps if max_steps > 0 else 0.0
        success = score >= 0.1
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

if __name__ == "__main__":
    main()
