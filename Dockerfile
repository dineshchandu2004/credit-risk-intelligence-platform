# Use standard official lightweight Python image
FROM python:3.10-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8501
ENV DOCKER_CONTAINER=true

# Set working directory inside container
WORKDIR /app

# Install system dependencies (needed for compilation of certain packages if needed)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    software-properties-common \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage Docker layer caching
COPY requirements.txt .

# Install Python packages
RUN pip install --no-cache-dir -r requirements.txt

# Copy all source files
COPY . .

# Expose Streamlit default port
EXPOSE 8501

# Healthcheck to monitor Streamlit status
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Command to execute Streamlit on container startup
ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
