FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt fastapi "uvicorn[standard]"

COPY src/ ./src/

EXPOSE 8080

CMD ["uvicorn", "src.api.server:app", "--host", "0.0.0.0", "--port", "8080"]
