"""
Email Triage Environment
"""

from environment.models import Action, Observation, Reward

def create_env(task_config=None):
    """Create a new environment instance"""
    from environment.email_env import EmailTriageEnv
    if task_config is None:
        task_config = {"task_type": "easy", "num_emails": 3}
    return EmailTriageEnv(task_config)

__all__ = ['create_env', 'Action', 'Observation', 'Reward']
