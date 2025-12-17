FROM nvcr.io/nvidia/tritonserver:23.10-py3

# Workdir inside container
WORKDIR /app

ENV PYTHONUNBUFFERED=1

# Install Python deps for FastAPI wrapper
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy code and model repository
COPY . /app

# Default ports for Triton (8000/8001/8002) and FastAPI (3000)
EXPOSE 8000 8001 8002 3000

# Launch Triton and FastAPI together
CMD ["bash", "/app/Docker/start.sh"]
