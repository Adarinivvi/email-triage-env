import uuid
from datetime import datetime
from typing import Dict, List, Tuple
from environment.models import Action, Observation, Reward, EnvState, Email, PriorityLevel

class EmailTriageEnv:
    def __init__(self, task_config: Dict, max_steps: int = 50):
        self.config = task_config
        self.max_steps = max_steps
        self.reset()
    
    def reset(self) -> Observation:
        self.emails = self._generate_emails()
        self.action_history = []
        self.current_step = 0
        self.resolved_emails = []
        return self._get_observation()
    
    def step(self, action: Action) -> Tuple[Observation, Reward, bool, Dict]:
        self.current_step += 1
        self.action_history.append(action)
        self._process_action(action)
        done = self._is_episode_done()
        reward = self._calculate_reward()
        return self._get_observation(), reward, done, {}
    
    def state(self) -> EnvState:
        return EnvState(
            emails=self.emails,
            action_history=self.action_history,
            episode_step=self.current_step,
            task_config=self.config
        )
    
    def _generate_emails(self) -> Dict[str, Email]:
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
            emails[email_id] = Email(
                id=email_id,
                from_address=from_addr,
                subject=subject,
                body=body,
                timestamp=datetime.now(),
                requires_response=requires
            )
        return emails
    
    def _process_action(self, action: Action):
        if action.action_type == "mark_resolved":
            if action.email_id in self.emails:
                self.emails[action.email_id].is_resolved = True
                if action.email_id not in self.resolved_emails:
                    self.resolved_emails.append(action.email_id)
        elif action.action_type == "draft_response" and action.content:
            pass
    
    def _calculate_reward(self) -> Reward:
        resolved = len(self.resolved_emails)
        total = len(self.emails)
        score = resolved / total if total > 0 else 0.0
        return Reward(value=score, components={"resolved": score}, feedback=f"Resolved {resolved}/{total}")
    
    def _is_episode_done(self) -> bool:
        all_resolved = all(e.is_resolved for e in self.emails.values())
        return all_resolved or self.current_step >= self.max_steps
    
    def _get_observation(self) -> Observation:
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
