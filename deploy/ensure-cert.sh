#!/bin/sh
# Runs from /docker-entrypoint.d before nginx starts. Mount a real certificate
# at /etc/nginx/certs/tls.crt + tls.key in production; for local testing a
# short-lived self-signed one is generated if none is present.
set -eu

CERT_DIR=/etc/nginx/certs
if [ ! -f "$CERT_DIR/tls.crt" ] || [ ! -f "$CERT_DIR/tls.key" ]; then
    echo "ensure-cert: no certificate mounted, generating a self-signed one for localhost (testing only)"
    mkdir -p "$CERT_DIR"
    openssl req -x509 -nodes -newkey rsa:2048 -days 30 \
        -subj "/CN=localhost" \
        -keyout "$CERT_DIR/tls.key" -out "$CERT_DIR/tls.crt" >/dev/null 2>&1
fi
