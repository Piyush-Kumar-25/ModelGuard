"""Transport only. All training, audits and lifecycle decisions stay in FastAPI."""
from dataclasses import dataclass
import re

import httpx


@dataclass
class APIError(Exception):
    message: str
    status: int = 0
    code: str = ""
    details: object = None

    def __str__(self):
        return self.message


class API:
    def __init__(self, base_url):
        self.base_url = base_url.rstrip("/")

    def request(self, method, path, *, binary=False, **kwargs):
        try:
            with httpx.Client(base_url=self.base_url, timeout=httpx.Timeout(90, connect=2),
                              trust_env=False) as client:
                response = client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise APIError("Cannot reach FastAPI. Check the backend URL and start the backend.") from exc
        if not response.is_success:
            try:
                body = response.json()
            except ValueError:
                body = {}
            error = body.get("error") or {}
            raise APIError(error.get("message", f"Backend returned HTTP {response.status_code}."),
                           response.status_code, error.get("code", ""), error.get("details"))
        if binary:
            match = re.search(r'filename="([^"]+)"', response.headers.get("content-disposition", ""))
            return response.content, match[1] if match else None
        try:
            return response.json()
        except ValueError as exc:
            raise APIError("The backend did not return a valid JSON response.", response.status_code) from exc

    def get(self, path, **kwargs):
        return self.request("GET", path, **kwargs)

    def post(self, path, json=None, **kwargs):
        return self.request("POST", path, json=json, **kwargs)

    def upload(self, path, name, content, **fields):
        return self.request("POST", path, files={"file": (name, content, "text/csv")},
                            data={k: str(v) for k, v in fields.items() if v not in ("", None)})
