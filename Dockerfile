# Image for validating the project: imports, tests and linting.
# It cannot control a game — sending key events to Roblox needs a real desktop
# session and (on Windows) pydirectinput. Run the app natively for that.
FROM python:3.11-slim

# OpenCV and MediaPipe need these shared libraries at import time.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-dev.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt

COPY . .

# Default to running the test suite. Override the command to lint or open a shell.
CMD ["pytest", "-q"]
