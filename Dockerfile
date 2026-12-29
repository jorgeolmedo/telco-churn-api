# Use a lightweight Python 3.12 base image
FROM python:3.12-slim

# Copy the official uv binary into the image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set the working directory inside the container
WORKDIR /app

# Copy dependency files first (so Docker caches installed packages)
COPY pyproject.toml uv.lock ./

# Install only production dependencies (skip pytest/httpx)
RUN uv sync --frozen --no-dev --no-install-project

# Copy only what the API needs to run
COPY src/ ./src/
COPY models/ ./models/

#ENV
ENV PYTHONPATH=/app/src
# Expose the port FastAPI runs on
EXPOSE 8000

# Run FastAPI with uvicorn inside the uv environment
CMD ["uv", "run", "--no-sync", "uvicorn", "telco_churn_api.app:app", "--host", "0.0.0.0", "--port", "8000"]