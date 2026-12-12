FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml LICENSE ./
COPY src/ ./src/
RUN pip install --no-cache-dir -e .
COPY scripts/ ./scripts/
COPY configs/ ./configs/
COPY results/ ./results/
ENV PYTHONPATH=src
EXPOSE 8000
CMD ["python", "-m", "demandops.app", "--host", "0.0.0.0"]
