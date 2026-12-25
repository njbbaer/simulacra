import base64
import copy
import os
import re
import unicodedata
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from typing import IO

import pdfplumber
import trafilatura
from curl_cffi.requests import AsyncSession
from curl_cffi.requests.errors import RequestsError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
DUPLICATE_MIN_CHARS = 40
PDF_X_TOLERANCE = 1.5


def retry_on(exception: type[BaseException], attempts: int):
    """Call up to `attempts` times, retrying on `exception` with exponential backoff."""
    return retry(
        retry=retry_if_exception_type(exception),
        stop=stop_after_attempt(attempts),
        wait=wait_exponential(),
        reraise=True,
    )


@retry_on(RequestsError, 3)
async def extract_url_content(text: str | None) -> tuple[str | None, str | None]:
    if not text:
        return text, None
    pattern = r'https?://[^\s<>"{}|\\^`\[\]]+'
    match = re.search(pattern, text)
    if not match:
        return text, None
    url = match.group(0)

    async with AsyncSession(impersonate="chrome124") as client:
        response = await client.get(url, allow_redirects=True, timeout=30)
    response.raise_for_status()

    content = trafilatura.extract(response.text)
    if not content:
        raise ValueError("Failed to extract content from URL")
    stripped = re.sub(r"\s+", " ", text.replace(url, "")).strip() or None
    return stripped, clean_web_text(content)


def clean_web_text(text: str) -> str:
    """Strip wiki edit and citation markers and drop repeated paragraphs."""
    text = re.sub(r"\[(?:\d+|edit|citation needed)\]", "", text)
    seen: set[str] = set()
    lines = []
    for line in text.splitlines():
        key = line.strip()
        if not key:
            continue
        if len(key) >= DUPLICATE_MIN_CHARS:
            if key in seen:
                continue
            seen.add(key)
        lines.append(line)
    return "\n".join(lines)


def parse_pdf(content: bytes) -> str:
    binary_data = BytesIO(content)
    with pdfplumber.open(binary_data) as pdf:
        pages = (page.extract_text(x_tolerance=PDF_X_TOLERANCE) for page in pdf.pages)
        text = "\n".join(pages)
        normalized = unicodedata.normalize("NFKD", text)
        return "".join(c for c in normalized if c.isprintable() or c in "\n\r\t ")


def make_base64_loader(base_dir: str):
    def load_base64(local_path: str) -> str:
        full_path = os.path.abspath(os.path.join(base_dir, local_path))
        with open(full_path, "rb") as file:
            return base64.b64encode(file.read()).decode("utf-8")

    return load_base64


def merge_dicts(dict1: dict, dict2: dict) -> dict:
    result = copy.deepcopy(dict1)
    for key, value in dict2.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_dicts(result[key], value)
        else:
            result[key] = value
    return result


def parse_value(value: str) -> bool | int | float | str:
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


@contextmanager
def atomic_write(path: str) -> Iterator[IO[str]]:
    """Open a temporary file that replaces `path` only once fully written."""
    temp = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        with open(temp, "w") as file:
            yield file
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.remove(temp)
