FROM node:20-bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    python3-dev \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Create Python virtual environment
RUN python3 -m venv /opt/venv

# Use the virtual environment by default
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt /app/requirements.txt

# Install Python dependencies inside the virtual environment
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY deepfake-mern/server/package*.json /app/deepfake-mern/server/
RUN cd /app/deepfake-mern/server && npm install

COPY . /app

WORKDIR /app/deepfake-mern/server

ENV NODE_ENV=production \
    PORT=5000 \
    CLIENT_URL=http://localhost:5173 \
    PYTHON_EXECUTABLE=python3 \
    MODEL_PATH=/app/models/best_model.pth \
    UPLOAD_DIR=/app/deepfake-mern/server/uploads

# Run as the image's unprivileged "node" user; it only needs to write uploads and logs.
RUN mkdir -p uploads logs && chown -R node:node /app/deepfake-mern/server
USER node

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3   CMD node -e "fetch('http://127.0.0.1:' + (process.env.PORT || 5000) + '/health').then((r) => process.exit(r.ok ? 0 : 1)).catch(() => process.exit(1))"

CMD ["npm", "start"]