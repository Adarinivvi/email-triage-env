from environment.email_env import EmailTriageEnv
from environment.models import Action, Observation, Reward, EnvState

def create_env(task_config=None):
    """Factory function for OpenEnv"""
    if task_config is None:
        task_config = {"task_type": "easy", "num_emails": 3}
    return EmailTriageEnv(task_config)

__all__ = ['EmailTriageEnv', 'create_env', 'Action', 'Observation', 'Reward', 'EnvState']
