#!/usr/bin/env python3
"""
Email Triage Environment - Rule-Based Inference Script
No API key required - uses intelligent rules
"""

import sys
from typing import List, Optional
from environment.email_env import EmailTriageEnv
from environment.models import Action

TASKS = {
    "easy": {"config": {"task_type": "easy", "num_emails": 3}, "max_steps": 30, "description": "Respond to all customer emails"},
    "medium": {"config": {"task_type": "medium", "num_emails": 4}, "max_steps": 40, "description": "Prioritize emails correctly"},
    "hard": {"config": {"task_type": "hard", "num_emails": 4}, "max_steps": 50, "description": "Handle complex scenarios"}
}

def log_start(task, env, model):
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step, action, reward, done, error):
    error_val = error if error else "null"
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error_val}", flush=True)

def log_end(success, steps, score, rewards):
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)

class RuleBasedAgent:
    def __init__(self):
        self.processed = set()
    
    def get_action(self, obs):
        if not obs.current_queue:
            return Action(action_type="mark_resolved", email_id="")
        
        email = obs.current_queue[0]
        
        # Mark as resolved after processing
        if email.id in self.processed:
            return Action(action_type="mark_resolved", email_id=email.id)
        
        # Draft response for first time
        self.processed.add(email.id)
        email_text = (email.subject + " " + email.body).lower()
        
        if "urgent" in email_text or "locked" in email_text:
            return Action(action_type="set_priority", email_id=email.id, priority="urgent")
        elif "shipping" in email_text or "order" in email_text:
            return Action(action_type="draft_response", email_id=email.id, content="Your order will ship within 2 business days.")
        elif "password" in email_text or "login" in email_text:
            return Action(action_type="draft_response", email_id=email.id, content="Please use the 'Forgot Password' link on our login page.")
        elif "billing" in email_text or "charge" in email_text:
            return Action(action_type="draft_response", email_id=email.id, content="I've checked your billing. A refund will be processed.")
        else:
            return Action(action_type="draft_response", email_id=email.id, content="Thank you for contacting support. Our team will assist you.")

def run_episode(task_name, task_config, task_desc):
    env = EmailTriageEnv(task_config, max_steps=task_config.get("max_steps", 30))
    obs = env.reset()
    agent = RuleBasedAgent()
    rewards = []
    steps_taken = 0
    done = False
    max_steps = task_config.get("max_steps", 30)
    
    for step in range(1, max_steps + 1):
        if done:
            break
        
        action = agent.get_action(obs)
        obs, reward, done, _ = env.step(action)
        rewards.append(reward.value)
        steps_taken = step
        
        log_step(step=step, action=f"{action.action_type}('{action.email_id}')", reward=reward.value, done=done, error=None)
        
        if done:
            break
    
    score = sum(rewards) / max_steps if max_steps > 0 else 0.0
    success = score >= 0.1
    return success, steps_taken, score, rewards

def main():
    for task_name, task_info in TASKS.items():
        log_start(task=task_name, env="email-triage-env", model="rule-based-agent")
        try:
            success, steps, score, rewards = run_episode(task_name, task_info["config"], task_info["description"])
            log_end(success=success, steps=steps, score=score, rewards=rewards)
        except Exception as e:
            log_end(success=False, steps=0, score=0.0, rewards=[])

if __name__ == "__main__":
    main()