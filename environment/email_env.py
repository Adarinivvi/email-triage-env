import uuid
import random
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple
from environment.models import (
    Action, Observation, Reward, EnvState, Email, 
    DraftResponse, PriorityLevel
)
from environment.graders import EmailTriageGrader

class EmailTriageEnv:
    """Real-world email triage and response environment"""
    
    def __init__(self, task_config: Dict, max_steps: int = 50):
        self.config = task_config
        self.max_steps = max_steps
        self.grader = EmailTriageGrader(task_config)
        self.reset()
    
    def reset(self) -> Observation:
        """Reset environment to initial state"""
        self.emails = self._generate_emails()
        self.draft_responses = {}
        self.action_history = []
        self.current_step = 0
        self.resolved_emails = []
        self.start_time = datetime.now()
        
        return self._get_observation()
    
    def step(self, action: Action) -> Tuple[Observation, Reward, bool, Dict]:
        """Execute one action and return next state"""
        self.current_step += 1
        self.action_history.append(action)
        
        # Process action
        feedback = self._process_action(action)
        
        # Check if episode is done
        done = self._is_episode_done()
        
        # Calculate reward
        reward = self._calculate_reward()
        
        # Get observation
        observation = self._get_observation()
        
        info = {
            "step": self.current_step,
            "action_taken": action.action_type,
            "feedback": feedback,
            "total_actions": len(self.action_history)
        }
        
        return observation, reward, done, info
    
    def state(self) -> EnvState:
        """Return current environment state"""
        return EnvState(
            emails=self.emails,
            draft_responses=self.draft_responses,
            action_history=self.action_history,
            episode_step=self.current_step,
            task_config=self.config,
            resolved_emails=self.resolved_emails
        )
    
    def _generate_emails(self) -> Dict[str, Email]:
        """Generate emails based on task configuration"""
        emails = {}
        task_type = self.config.get("task_type", "easy")
        num_emails = self.config.get("num_emails", 5)
        
        templates = self._get_email_templates(task_type)
        selected = random.sample(templates, min(num_emails, len(templates)))
        
        for i, template in enumerate(selected):
            email_id = f"email_{i}_{uuid.uuid4().hex[:4]}"
            emails[email_id] = Email(
                id=email_id,
                from_address=template["from"],
                subject=template["subject"],
                body=template["body"],
                timestamp=datetime.now() - timedelta(minutes=random.randint(1, 120)),
                requires_response=template.get("requires_response", True)
            )
        
        return emails
    
    def _get_email_templates(self, task_type: str) -> List[Dict]:
        """Get email templates for different difficulty levels"""
        
        if task_type == "easy":
            return [
                {
                    "from": "customer@example.com",
                    "subject": "Question about shipping",
                    "body": "When will my order #12345 arrive? I ordered it last week.",
                    "requires_response": True
                },
                {
                    "from": "user@domain.com",
                    "subject": "Password reset",
                    "body": "I can't log into my account. Please help me reset my password.",
                    "requires_response": True
                },
                {
                    "from": "client@business.com",
                    "subject": "Billing question",
                    "body": "I was charged twice for my subscription this month. Can you fix this?",
                    "requires_response": True
                }
            ]
        
        elif task_type == "medium":
            return [
                {
                    "from": "angry@customer.com",
                    "subject": "URGENT: My account is locked!",
                    "body": "I've been locked out for 2 hours and I need access NOW for an important meeting!",
                    "requires_response": True
                },
                {
                    "from": "confused@user.com",
                    "subject": "Feature request",
                    "body": "I think you should add dark mode. Also, the mobile app is slow.",
                    "requires_response": False
                },
                {
                    "from": "billing@company.com",
                    "subject": "Refund request",
                    "body": "Please process a refund for order #67890. The product was defective.",
                    "requires_response": True
                },
                {
                    "from": "partner@vendor.com",
                    "subject": "Partnership inquiry",
                    "body": "We'd like to discuss a potential partnership. Please have someone contact me.",
                    "requires_response": True
                }
            ]
        
        else:  # hard
            return [
                {
                    "from": "emotional@customer.com",
                    "subject": "Very upset with your service",
                    "body": "I've been a customer for 5 years and this is how you treat me? My issue has been going on for 3 weeks with no resolution. I'm extremely frustrated and considering canceling my account and writing negative reviews everywhere.",
                    "requires_response": True
                },
                {
                    "from": "legal@threat.com",
                    "subject": "Legal action notice",
                    "body": "Your company has violated our agreement. Our attorneys will be in touch unless this is resolved immediately. This is a formal notice of intent to sue.",
                    "requires_response": True
                },
                {
                    "from": "confused@enterprise.com",
                    "subject": "Complex integration issue",
                    "body": "We're trying to integrate your API with our legacy system but encountering authentication errors in the OAuth flow when redirecting from our corporate proxy that uses self-signed certificates. Can you provide a workaround?",
                    "requires_response": True
                },
                {
                    "from": "urgent@startup.com",
                    "subject": "Production outage - CRITICAL",
                    "body": "Our entire production system is down because of your service. Every minute costs us $10,000. Need immediate assistance!",
                    "requires_response": True
                }
            ]
    
    def _process_action(self, action: Action) -> str:
        """Process an action and update state"""
        
        if action.action_type == "draft_response":
            if action.email_id in self.emails:
                self.draft_responses[action.email_id] = DraftResponse(
                    email_id=action.email_id,
                    response_text=action.content or "",
                    confidence_score=0.8
                )
                return f"Drafted response for {action.email_id}"
            return "Email not found"
        
        elif action.action_type == "set_priority":
            if action.email_id in self.emails and action.priority:
                self.emails[action.email_id].priority = action.priority
                return f"Set priority for {action.email_id} to {action.priority}"
            return "Invalid priority assignment"
        
        elif action.action_type == "categorize":
            if action.email_id in self.emails and action.category:
                self.emails[action.email_id].category = action.category
                return f"Categorized {action.email_id} as {action.category}"
            return "Invalid categorization"
        
        elif action.action_type == "mark_resolved":
            if action.email_id in self.emails:
                self.emails[action.email_id].is_resolved = True
                if action.email_id not in self.resolved_emails:
                    self.resolved_emails.append(action.email_id)
                return f"Marked {action.email_id} as resolved"
            return "Email not found"
        
        elif action.action_type == "escalate":
            return f"Escalated {action.email_id} to human supervisor"
        
        elif action.action_type == "request_info":
            if action.content:
                return f"Requested additional info for {action.email_id}: {action.content[:50]}..."
            return f"Requested info for {action.email_id}"
        
        return "Unknown action"
    
    def _calculate_reward(self) -> Reward:
        """Calculate reward based on current state and task difficulty"""
        
        task_type = self.config.get("task_type", "easy")
        emails_list = list(self.emails.values())
        
        if task_type == "easy":
            score, components = self.grader.grade_easy_task(
                self.action_history, emails_list, self.draft_responses
            )
        elif task_type == "medium":
            score, components = self.grader.grade_medium_task(
                self.action_history, emails_list, self.draft_responses
            )
        else:  # hard
            score, components = self.grader.grade_hard_task(
                self.action_history, emails_list, self.draft_responses
            )
        
        # Add time pressure penalty
        time_elapsed = (datetime.now() - self.start_time).seconds
        if time_elapsed > 120:  # After 2 minutes
            score *= max(0, 1 - (time_elapsed - 120) / 300)
        
        # Add progress bonus
        resolved_count = len(self.resolved_emails)
        if resolved_count > 0:
            progress_bonus = min(0.2, resolved_count * 0.05)
            score = min(1.0, score + progress_bonus)
            components["progress_bonus"] = progress_bonus
        
        return Reward(
            value=score,
            components=components,
            feedback=f"Task progress: {resolved_count}/{len(self.emails)} emails resolved"
        )
    
    def _is_episode_done(self) -> bool:
        """Check if episode should end"""
        # End if all emails resolved
        all_resolved = all(email.is_resolved for email in self.emails.values())
        
        # End if max steps reached
        max_steps_reached = self.current_step >= self.max_steps
        
        # End if time limit exceeded (5 minutes)
        time_elapsed = (datetime.now() - self.start_time).seconds
        time_exceeded = time_elapsed > 300
        
        return all_resolved or max_steps_reached or time_exceeded
    
    def _get_observation(self) -> Observation:
        """Build current observation"""
        emails_list = list(self.emails.values())
        unread = [e for e in emails_list if not e.is_resolved]
        urgent = [e for e in emails_list if e.priority == PriorityLevel.URGENT]
        
        time_elapsed = (datetime.now() - self.start_time).seconds
        time_remaining = max(0, 300 - time_elapsed)
        
        recent = [f"{a.action_type} on {a.email_id}" for a in self.action_history[-5:]]
        
        return Observation(
            current_queue=unread[:10],  # Limit to 10 for observation
            unread_count=len(unread),
            urgent_count=len(urgent),
            time_remaining=time_remaining,
            recent_actions=recent,
            inbox_size=len(emails_list),
            performance_metrics={
                "resolved": len(self.resolved_emails),
                "drafted": len(self.draft_responses),
                "total_actions": len(self.action_history)
            }
        )