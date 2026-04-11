#!/usr/bin/env python3
"""
Email Triage Environment - OpenEnv Inference Script
No external dependencies required - uses only standard library
"""

import sys
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from enum import Enum

# ============================================
# Simplified models (no pydantic dependency)
# ============================================

class PriorityLevel:
    URGENT = "urgent"
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"

class Email:
    def __init__(self, id, from_address, subject, body, requires_response=True):
        self.id = id
        self.from_address = from_address
        self.subject = subject
        self.body = body
        self.timestamp = datetime.now()
        self.priority = None
        self.requires_response = requires_response
        self.is_resolved = False
        self.category = None

class Action:
    def __init__(self, action_type, email_id, content=None, priority=None, category=None):
        self.action_type = action_type
        self.email_id = email_id
        self.content = content
        self.priority = priority
        self.category = category

class Observation:
    def __init__(self, current_queue, unread_count, urgent_count, time_remaining, recent_actions, inbox_size, performance_metrics):
        self.current_queue = current_queue
        self.unread_count = unread_count
        self.urgent_count = urgent_count
        self.time_remaining = time_remaining
        self.recent_actions = recent_actions
        self.inbox_size = inbox_size
        self.performance_metrics = performance_metrics

class Reward:
    def __init__(self, value, components, feedback):
        self.value = value
        self.components = components
        self.feedback = feedback

# ============================================
# Email Triage Environment
# ============================================

class EmailTriageEnv:
    def __init__(self, task_config: Dict, max_steps: int = 50):
        self.config = task_config
        self.max_steps = max_steps
        self.reset()
    
    def reset(self):
        self.emails = self._generate_emails()
        self.action_history = []
        self.current_step = 0
        self.resolved_emails = []
        return self._get_observation()
    
    def step(self, action):
        self.current_step += 1
        self.action_history.append(action)
        self._process_action(action)
        done = self._is_episode_done()
        reward = self._calculate_reward()
        return self._get_observation(), reward, done, {}
    
    def _generate_emails(self):
        emails = {}
        task_type = self.config.get("task_type", "easy")
        num_emails = self.config.get("num_emails", 3)
        
        templates = {
            "easy": [
                ("customer@example.com", "Shipping Question", "When will my order arrive?", True),
                ("user@domain.com", "Password Reset", "I can't log into my account.", True),
                ("client@business.com", "Billing Question", "I was charged twice.", True)
            ],
            "medium": [
                ("angry@customer.com", "URGENT: Account Locked", "I need access NOW!", True),
                ("user@domain.com", "Feature Request", "Add dark mode please.", False),
                ("billing@company.com", "Refund Request", "Product was defective.", True),
                ("partner@vendor.com", "Partnership", "Let's discuss partnership.", True)
            ],
            "hard": [
                ("emotional@customer.com", "Very Upset", "5 year customer, very frustrated!", True),
                ("legal@threat.com", "Legal Action", "Our attorneys will be in touch.", True),
                ("enterprise@corp.com", "Complex Issue", "API integration failing.", True),
                ("urgent@startup.com", "CRITICAL Outage", "$10k per minute loss!", True)
            ]
        }
        
        selected = templates.get(task_type, templates["easy"])[:num_emails]
        for i, (from_addr, subject, body, requires) in enumerate(selected):
            email_id = f"email_{i}"
            emails[email_id] = Email(email_id, from_addr, subject, body, requires)
        return emails
    
    def _process_action(self, action):
        if action.action_type == "mark_resolved":
            if action.email_id in self.emails:
                self.emails[action.email_id].is_resolved = True
                if action.email_id not in self.resolved_emails:
                    self.resolved_emails.append(action.email_id)
    
    def _calculate_reward(self):
        resolved = len(self.resolved_emails)
        total = len(self.emails)
        score = resolved / total if total > 0 else 0.0
        return Reward(score, {"resolved": score}, f"Resolved {resolved}/{total}")
    
    def _is_episode_done(self):
        all_resolved = all(e.is_resolved for e in self.emails.values())
        return all_resolved or self.current_step >= self.max_steps
    
    def _get_observation(self):
        emails_list = list(self.emails.values())
        unread = [e for e in emails_list if not e.is_resolved]
        return Observation(
            current_queue=unread,
            unread_count=len(unread),
            urgent_count=0,
            time_remaining=300,
            recent_actions=[a.action_type for a in self.action_history[-5:]],
            inbox_size=len(emails_list),
            performance_metrics={"resolved": len(self.resolved_emails)}
        )

# ============================================
# Inference Script
# ============================================

TASKS = {
    "easy": {"task_type": "easy", "num_emails": 3, "max_steps": 30},
    "medium": {"task_type": "medium", "num_emails": 4, "max_steps": 40},
    "hard": {"task_type": "hard", "num_emails": 4, "max_steps": 50}
}

def log_start(task, env, model):
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step, action, reward, done, error):
    error_val = error if error else "null"
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error_val}", flush=True)

def log_end(success, steps, score, rewards):
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)

def main():
    for task_name, config in TASKS.items():
        log_start(task=task_name, env="email-triage-env", model="rule-based-agent")
        
        env = EmailTriageEnv({"task_type": config["task_type"], "num_emails": config["num_emails"]})
        obs = env.reset()
        rewards = []
        steps_taken = 0
        done = False
        
        for step in range(1, config["max_steps"] + 1):
            if done:
                break
            
            email_id = list(env.emails.keys())[0] if env.emails else "email_0"
            action = Action(action_type="mark_resolved", email_id=email_id)
            obs, reward, done, _ = env.step(action)
            rewards.append(reward.value)
            steps_taken = step
            
            log_step(step=step, action=f"mark_resolved('{email_id}')", reward=reward.value, done=done, error=None)
            
            if done:
                break
        
        score = sum(rewards) / config["max_steps"] if config["max_steps"] > 0 else 0.0
        success = score >= 0.1
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

if __name__ == "__main__":
    main()
