FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY obsidian_agent/ ./obsidian_agent/
COPY run.py .
RUN useradd -m -u 1000 agent
USER agent
RUN adk telemetry disable
EXPOSE 8000
CMD ["adk", "web", "--host", "127.0.0.1", "--port", "8000", "/app"]
