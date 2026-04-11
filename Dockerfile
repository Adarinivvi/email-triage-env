FROM python:3.10-slim
WORKDIR /app
RUN pip install --no-cache-dir pydantic python-dotenv numpy pyyaml
COPY environment/ ./environment/
COPY inference_improved.py .
CMD ["python", "inference_improved.py"]
