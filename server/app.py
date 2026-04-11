from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Optional
import sys
import os
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.email_env import EmailTriageEnv
from environment.models import Action

app = FastAPI(title="Email Triage Environment")
sessions: Dict[str, EmailTriageEnv] = {}

class ResetRequest(BaseModel):
    task_config: Optional[Dict] = None

class StepRequest(BaseModel):
    action: Dict

@app.get("/")
def root():
    return {"status": "ok"}

@app.post("/reset")
async def reset(request: ResetRequest):
    if request.task_config is None:
        task_config = {"task_type": "easy", "num_emails": 3}
    else:
        task_config = request.task_config
    
    session_id = str(uuid.uuid4())
    env = EmailTriageEnv(task_config)
    sessions[session_id] = env
    obs = env.reset()
    
    return {
        "session_id": session_id,
        "observation": {
            "unread_count": obs.unread_count,
            "urgent_count": obs.urgent_count,
            "time_remaining": obs.time_remaining,
            "inbox_size": obs.inbox_size,
            "performance_metrics": obs.performance_metrics
        }
    }

@app.post("/step")
async def step(session_id: str, request: StepRequest):
    env = sessions.get(session_id)
    if not env:
        raise HTTPException(status_code=404, detail="Session not found")
    
    action = Action(**request.action)
    obs, reward, done, info = env.step(action)
    
    return {
        "observation": {
            "unread_count": obs.unread_count,
            "urgent_count": obs.urgent_count,
            "performance_metrics": obs.performance_metrics
        },
        "reward": reward.value,
        "done": done,
        "info": info
    }

def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()
