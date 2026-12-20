"""Task credentials for the built-in HTTP object server."""

import base64
import hmac
import json
import time
from urllib.parse import unquote, urlsplit


def sign_scope(
    key: str,
    reads: set[str],
    namespace: str | None,
    expires_at: float,
    *,
    read_prefixes: set[str] | None = None,
) -> str:
    def path(uri: str) -> str:
        return unquote(urlsplit(uri).path).rstrip("/")

    claims = {
        "reads": sorted(path(u) for u in reads),
        "read_prefixes": sorted({path(u) for u in read_prefixes or ()}),
        "write_namespace": path(namespace) if namespace else None,
        "exp": expires_at,
    }
    data = base64.urlsafe_b64encode(json.dumps(claims, allow_nan=False, separators=(",", ":")).encode())
    signature = hmac.digest(key.encode(), data, "sha256")
    return data.decode() + "." + signature.hex()


def authorized(key: str, header: str, path: str, method: str, listing: bool = False) -> bool:
    if not key:
        return True
    if not header.startswith("Bearer "):
        return False
    token = header[7:].encode()
    if hmac.compare_digest(token, key.encode()):
        return True
    data, _, mac = token.partition(b".")
    expected = hmac.digest(key.encode(), data, "sha256").hex().encode()
    if not hmac.compare_digest(mac, expected):
        return False
    claims = json.loads(base64.urlsafe_b64decode(data))
    if time.time() >= claims["exp"]:
        return False
    ns = claims["write_namespace"]
    if ns and (path == ns or path.startswith(ns + "/")):
        return True
    return (
        method in ("GET", "HEAD")
        and not listing
        and (
            path in claims["reads"]
            or any(path.startswith(prefix + "/") for prefix in claims.get("read_prefixes", ()))
        )
    )
