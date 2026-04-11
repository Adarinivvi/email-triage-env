"""
Simplified models for Email Triage Environment
"""

from datetime import datetime
from typing import List, Dict


class Email:
    """Email model"""
    def __init__(self, id: str, from_address: str, subject: str, body: str, 
                 requires_response: bool = True):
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
    """Action model for agent"""
    def __init__(self, action_type: str, email_id: str, content: str = None, 
                 priority: str = None, category: str = None):
        self.action_type = action_type
        self.email_id = email_id
        self.content = content
        self.priority = priority
        self.category = category


class Observation:
    """Observation model"""
    def __init__(self, current_queue: List, unread_count: int, urgent_count: int,
                 time_remaining: int, recent_actions: List, inbox_size: int, 
                 performance_metrics: Dict):
        self.current_queue = current_queue
        self.unread_count = unread_count
        self.urgent_count = urgent_count
        self.time_remaining = time_remaining
        self.recent_actions = recent_actions
        self.inbox_size = inbox_size
        self.performance_metrics = performance_metrics


class Reward:
    """Reward model"""
    def __init__(self, value: float, components: Dict, feedback: str):
        self.value = value
        self.components = components
        self.feedback = feedback
