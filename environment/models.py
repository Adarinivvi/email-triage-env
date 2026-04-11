from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Literal
from datetime import datetime
from enum import Enum

class PriorityLevel(str, Enum):
    URGENT = "urgent"
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"

class Email(BaseModel):
    id: str
    from_address: str
    subject: str
    body: str
    timestamp: datetime
    priority: Optional[PriorityLevel] = None
    requires_response: bool = True
    is_resolved: bool = False
    category: Optional[str] = None

class DraftResponse(BaseModel):
    email_id: str
    response_text: str
    confidence_score: float = Field(ge=0.0, le=1.0)

class Action(BaseModel):
    action_type: Literal["draft_response", "set_priority", "categorize", "mark_resolved", "escalate", "request_info"]
    email_id: str
    content: Optional[str] = None
    priority: Optional[PriorityLevel] = None
    category: Optional[str] = None

class Observation(BaseModel):
    current_queue: List[Email]
    unread_count: int
    urgent_count: int
    time_remaining: int  # seconds left in episode
    recent_actions: List[str]
    inbox_size: int
    performance_metrics: Dict[str, float]

class Reward(BaseModel):
    value: float = Field(ge=0.0, le=1.0)
    components: Dict[str, float]
    feedback: str

class EnvState(BaseModel):
    emails: Dict[str, Email]
    draft_responses: Dict[str, DraftResponse]
    action_history: List[Action]
    episode_step: int
    task_config: Dict
    resolved_emails: List[str]