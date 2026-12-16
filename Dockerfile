FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY frontend ./frontend
COPY AI_Intern_support_tickets.xlsx ./
COPY run.py ./

RUN mkdir -p /app/data

EXPOSE 8000 8501

# Default: FastAPI backend. The Streamlit service overrides this command in docker-compose.yml.
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
