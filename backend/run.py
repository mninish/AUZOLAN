from __future__ import annotations

import argparse
import ipaddress
import os
import secrets
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import uvicorn

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.coordinator import detect_lan_ip  # noqa: E402

CERTS_DIR = BASE_DIR / ".certs"
WORKER_DIST = BASE_DIR.parent / "worker" / "dist"


def _ensure_self_signed_cert(lan_ip: str) -> tuple[Path, Path]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    CERTS_DIR.mkdir(parents=True, exist_ok=True)
    cert_path = CERTS_DIR / "lan-cert.pem"
    key_path = CERTS_DIR / "lan-key.pem"

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Auzolan LAN Coordinator")])

    san_entries: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    try:
        ip_obj = ipaddress.ip_address(lan_ip)
        if lan_ip != "127.0.0.1":
            san_entries.append(x509.IPAddress(ip_obj))
    except ValueError:
        pass

    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=30))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(key, hashes.SHA256())
    )

    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Auzolan Coordinator & LAN Model Host")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    parser.add_argument("--ssl-certfile", default=None, help="TLS cert for LAN HTTPS (unlocks WebGPU on phones)")
    parser.add_argument("--ssl-keyfile", default=None, help="TLS private key")
    parser.add_argument(
        "--auto-https",
        action="store_true",
        help="Generate a self-signed LAN TLS cert (with SAN for local IP) so mobile browsers expose WebGPU",
    )
    parser.add_argument("--pin", default=None, help="Organizer PIN (use 'none' to disable auth)")
    parser.add_argument(
        "--protect-reads",
        action="store_true",
        help="Require Organizer PIN on read endpoints (/api/cluster, /api/jobs*, /ws/dashboard) as well as mutations",
    )
    parser.add_argument(
        "--worker-token",
        default=None,
        help="Require a worker join token on /ws/worker (pass 'auto' to generate a random token)",
    )
    args = parser.parse_args()

    lan_ip = detect_lan_ip()
    certfile = args.ssl_certfile
    keyfile = args.ssl_keyfile
    if args.auto_https and not certfile:
        cpath, kpath = _ensure_self_signed_cert(lan_ip)
        certfile, keyfile = str(cpath), str(kpath)

    if args.pin is not None:
        os.environ["AUZOLAN_PIN"] = "" if args.pin.lower() == "none" else args.pin
    elif "AUZOLAN_PIN" not in os.environ:
        os.environ["AUZOLAN_PIN"] = f"{secrets.randbelow(900000) + 100000}"
    if args.protect_reads:
        os.environ["AUZOLAN_PROTECT_READS"] = "1"
    if args.worker_token is not None:
        os.environ["AUZOLAN_WORKER_TOKEN"] = (
            secrets.token_urlsafe(8) if args.worker_token.lower() == "auto" else args.worker_token
        )

    scheme = "https" if certfile else "http"
    os.environ["AUZOLAN_PORT"] = str(args.port)
    os.environ["AUZOLAN_SCHEME"] = scheme

    pin = os.environ["AUZOLAN_PIN"]
    worker_token = os.environ.get("AUZOLAN_WORKER_TOKEN", "")
    print("\n=== Auzolan Coordinator ===")
    if not WORKER_DIST.exists():
        print("[WARN] worker/dist/ not found. Run `npm run build` in worker/ first.")
    print(f"Organizer URL : {scheme}://localhost:{args.port}/{f'?pin={pin}' if pin else ''}")
    print(f"LAN Join URL  : {scheme}://{lan_ip}:{args.port}/worker{f'?token={worker_token}' if worker_token else ''}")
    print(f"Organizer PIN : {pin or '(disabled)'}")
    if worker_token:
        print(f"Worker Token  : {worker_token}")
    if args.auto_https:
        print("HTTPS Mode    : self-signed LAN cert (accept browser cert prompt once on phones to unlock WebGPU)")
    print("===========================\n")

    uvicorn.run(
        "app.main:app",
        app_dir=str(BASE_DIR),
        host=args.host,
        port=args.port,
        ssl_certfile=certfile,
        ssl_keyfile=keyfile,
        reload=False,
    )


if __name__ == "__main__":
    main()
