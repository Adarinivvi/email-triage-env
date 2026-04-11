from fastapi import FastAPI
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = FastAPI(title="Email Triage Environment")

@app.get("/")
def root():
    return {"status": "ok"}

@app.post("/reset")
def reset():
    return {"session_id": "123", "observation": {"unread_count": 3}}

@app.post("/step")
def step():
    return {"reward": 0.5, "done": False}

def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()
