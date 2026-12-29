import ast
import base64
import difflib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

# Single-file mode (no .env file required)
BASE_DIR = Path(__file__).resolve().parent

DEFAULT_BASE_URL = os.getenv("MEOAI_BASE_URL", "https://api.meoai.top/v1").rstrip("/")
DEFAULT_API_KEY = (
    os.getenv("MEOAI_API_KEY", "").strip()
    or "meo_live_05817d52927af63e2afdc3f775a7cff51df942135c1124ec"
)
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "deepseek/deepseek-v4.1-flash-1017-jb").strip()

# Keep workspace isolated outside the flat source folder so Render stays clean
WORKSPACE_DIR = Path(
    os.getenv("WORKSPACE_DIR") or (Path(tempfile.gettempdir()) / "huydaixu_coder_python_ws")
).resolve()

FALLBACK_MODELS: List[Dict[str, Any]] = [
    {
        "id": "deepseek/deepseek-v4.1-flash-1017-jb",
        "name": "DeepSeek-V4.1-Flash-1017 JB",
        "context_length": 1000000,
        "capabilities": {"vision": True, "reasoning": True, "tools": True},
    },
    {
        "id": "z-ai/glm-5.3-flash-jb",
        "name": "GLM-5.3-Flash JB",
        "context_length": 1000000,
        "capabilities": {"vision": True, "reasoning": True, "tools": True},
    },
    {
        "id": "deepseek/deepseek-v4.1-flash-1214",
        "name": "DeepSeek-V4.1-Flash-1214",
        "context_length": 1000000,
        "capabilities": {"vision": True, "reasoning": True, "tools": True},
    },
    {
        "id": "deepseek/deepseek-v4.1-flash-1214-jb",
        "name": "DeepSeek-V4.1-Flash-1214 JB",
        "context_length": 1000000,
        "capabilities": {"vision": True, "reasoning": True, "tools": True},
    },
    {
        "id": "z-ai/glm-5.3-flash",
        "name": "GLM-5.3-Flash",
        "context_length": 1000000,
        "capabilities": {"vision": True, "reasoning": True, "tools": True},
    },
    {
        "id": "deepseek/deepseek-v4.1-flash-1017",
        "name": "DeepSeek-V4.1-Flash-1017",
        "context_length": 1000000,
        "capabilities": {"vision": True, "reasoning": True, "tools": True},
    },
]

# Allowed file extensions for Python-only workspace
PYTHON_EXTENSIONS = {".py", ".pyw", ".pyi"}
SUPPORT_TEXT_EXTENSIONS = {
    ".txt", ".json", ".md", ".csv", ".tsv", ".toml", ".cfg", ".ini",
    ".yaml", ".yml", ".env", ".example", ".gitignore", ".html", ".htm",
    ".css", ".js", ".mjs", ".cjs", ".ts", ".jsx", ".tsx", ".svg", ".sql", ".xml", ".log",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
ALLOWED_EXTENSIONS = PYTHON_EXTENSIONS | SUPPORT_TEXT_EXTENSIONS | IMAGE_EXTENSIONS
ALLOWED_BASENAMES = {
    "requirements.txt", "Dockerfile", "Procfile", "runtime.txt", "render.yaml",
    ".env", ".gitignore", "Makefile", "LICENSE", "README", "README.md", "pyproject.toml",
}
SKIP_DIR_PARTS = {"__MACOSX", ".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache", ".mypy_cache"}

MAX_ZIP_FILES = 300
MAX_ZIP_TOTAL_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_SINGLE_FILE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_AGENT_STEPS = 12

# Undo stacks per workspace file path (in memory)
UNDO_HISTORY: Dict[str, List[str]] = {}
# Uploaded attachments for AI Chat (ZIP / files / images), capped LRU
CHAT_ATTACHMENTS: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
MAX_CHAT_ATTACHMENTS = 30
# Cache models list briefly
MODEL_CACHE: Dict[str, Any] = {"ts": 0.0, "models": FALLBACK_MODELS, "key_hint": ""}

STARTER_FILES: Dict[str, str] = {
    "main.py": '''"""
HuyDaiXuCoderPython — Demo Python Web Preview & API
Bấm nút 'Chạy' để chạy script hoặc 'Preview' để xem giao diện HTML!
"""
from datetime import datetime


def build_greeting(name: str = "HuyDaiXu") -> str:
    now = datetime.now().strftime("%H:%M:%S • %d/%m/%Y")
    return f"Xin chào {name}! Python đang chạy lúc {now}"


def render_preview_html() -> str:
    greeting = build_greeting()
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <style>
    body {{
      margin: 0; padding: 24px; min-height: 100vh;
      font-family: 'Inter', system-ui, sans-serif;
      background: radial-gradient(circle at top left, #083344, #070b14 60%);
      color: #e2e8f0;
    }}
    .card {{
      max-width: 520px; margin: 0 auto; padding: 24px;
      border-radius: 16px;
      background: rgba(15, 23, 42, 0.85);
      border: 1px solid rgba(34, 211, 238, 0.25);
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
    }}
    .badge {{
      display: inline-block; padding: 4px 10px; border-radius: 999px;
      background: rgba(6, 182, 212, 0.16); color: #67e8f9;
      font-size: 12px; font-weight: 600; margin-bottom: 12px;
    }}
    h1 {{ margin: 0 0 8px; font-size: 22px; color: #f8fafc; }}
    p {{ margin: 0 0 14px; color: #94a3b8; line-height: 1.5; }}
    .time {{
      padding: 10px 12px; border-radius: 10px;
      background: rgba(2, 6, 23, 0.7); border: 1px solid rgba(148, 163, 184, 0.15);
      font-family: monospace; color: #34d399; font-size: 13px;
    }}
  </style>
</head>
<body>
  <div class="card">
    <div class="badge">Python Preview Ready</div>
    <h1>HuyDaiXuCoderPython</h1>
    <p>Hãy thử bảo AI: <em>"Mở main.py và thêm thống kê CPU/RAM giả lập vào thẻ card"</em> để xem AI mở file &amp; vá đúng dòng cần sửa.</p>
    <div class="time">{greeting}</div>
  </div>
</body>
</html>"""


if __name__ == "__main__":
    print(build_greeting())
    print(render_preview_html())
''',
    "calculator.py": '''"""Module tính toán mẫu để test AI sửa từng dòng (surgical patch)."""
from typing import List


def add(a: float, b: float) -> float:
    return a + b


def average(numbers: List[float]) -> float:
    if not numbers:
        return 0.0
    return sum(numbers) / len(numbers)


def summarize(numbers: List[float]) -> dict:
    return {
        "count": len(numbers),
        "sum": sum(numbers),
        "min": min(numbers) if numbers else None,
        "max": max(numbers) if numbers else None,
        "avg": round(average(numbers), 2),
    }


if __name__ == "__main__":
    sample = [12, 7, 19, 24, 5, 16]
    print("Dữ liệu mẫu:", sample)
    print("Tổng hợp:", summarize(sample))
''',
    "utils.py": '''"""Các hàm tiện ích Python dùng chung."""
import json
from pathlib import Path


def load_json(path: str, default=None):
    p = Path(path)
    if not p.exists():
        return {} if default is None else default
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(path: str, data) -> None:
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
''',
    "requirements.txt": """# Thêm thư viện Python của dự án tại đây
""",
}

app = FastAPI(title="HuyDaiXuCoderPython VIP LIVE API", version="7.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)


@app.exception_handler(Exception)
async def global_json_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"ok": False, "detail": exc.detail})
    return JSONResponse(
        status_code=500,
        content={"ok": False, "detail": f"Lỗi server nội bộ: {type(exc).__name__}: {str(exc)[:300]}"},
    )


# ============================================================
# WORKSPACE & FILE HELPERS
# ============================================================
def ensure_workspace(seed_if_empty: bool = True) -> None:
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    if seed_if_empty and not any(WORKSPACE_DIR.rglob("*")):
        for rel, content in STARTER_FILES.items():
            target = WORKSPACE_DIR / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")


def normalize_rel_path(raw_path: str) -> str:
    cleaned = (raw_path or "").replace("\\", "/").strip()
    cleaned = re.sub(r"/+", "/", cleaned)
    cleaned = cleaned.lstrip("/")
    if not cleaned or cleaned == ".":
        raise HTTPException(status_code=400, detail="Đường dẫn file không hợp lệ.")
    parts = [p for p in cleaned.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise HTTPException(status_code=400, detail="Không cho phép truy cập ngoài workspace (../).")
    return "/".join(parts)


def safe_resolve(rel_path: str) -> Tuple[str, Path]:
    norm = normalize_rel_path(rel_path)
    full = (WORKSPACE_DIR / norm).resolve()
    try:
        full.relative_to(WORKSPACE_DIR)
    except ValueError:
        raise HTTPException(status_code=400, detail="Đường dẫn vượt khỏi thư mục workspace.")
    return norm, full


def is_skipped_path(rel_path: str) -> bool:
    parts = rel_path.replace("\\", "/").split("/")
    for p in parts:
        if p in SKIP_DIR_PARTS or p.startswith(".DS_Store"):
            return True
    return False


def is_allowed_filename(filename: str) -> bool:
    name = Path(filename).name
    if name in ALLOWED_BASENAMES:
        return True
    ext = Path(name).suffix.lower()
    if ext in ALLOWED_EXTENSIONS:
        return True
    # Allow dotfiles like .env.local
    if name.startswith(".env"):
        return True
    return False


def is_python_file(path: str) -> bool:
    return Path(path).suffix.lower() in PYTHON_EXTENSIONS


def is_image_file(path: str) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def check_python_syntax(code: str, filename: str = "<string>") -> Dict[str, Any]:
    try:
        ast.parse(code, filename=filename)
        return {"ok": True, "error": None, "line": None, "offset": None}
    except SyntaxError as exc:
        return {
            "ok": False,
            "error": f"{exc.msg}",
            "line": exc.lineno,
            "offset": exc.offset,
            "text": (exc.text or "").rstrip(),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "line": None, "offset": None}


def decode_text_safe(raw_bytes: bytes) -> str:
    """Decode uploaded source files cleanly across UTF-8, UTF-8-SIG, CP1258 (VN Windows), and Latin-1."""
    for enc in ("utf-8-sig", "utf-8", "cp1258", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def analyze_python_static(code: str, filename: str = "<string>") -> List[Dict[str, Any]]:
    """Lightweight AST static analyzer for common Python bugs and code smells."""
    warnings: List[Dict[str, Any]] = []
    try:
        tree = ast.parse(code, filename=filename)
    except SyntaxError:
        return warnings

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            warnings.append({
                "line": node.lineno,
                "kind": "bare_except",
                "message": "Nên bắt lỗi cụ thể (ví dụ `except Exception as e:`) thay vì `except:` trống.",
            })
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in list(node.args.defaults) + [x for x in node.args.kw_defaults if x is not None]:
                if isinstance(d, (ast.List, ast.Dict, ast.Set)):
                    warnings.append({
                        "line": node.lineno,
                        "kind": "mutable_default",
                        "message": f"Hàm `{node.name}` dùng giá trị mặc định khả biến ([], {{}}, set). Nên dùng `None`.",
                    })
                    break
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
            warnings.append({
                "line": node.lineno,
                "kind": "unsafe_call",
                "message": f"Cảnh báo bảo mật: sử dụng `{node.func.id}()` — hãy cân nhắc `ast.literal_eval()` nếu chỉ parse dữ liệu.",
            })
    return warnings[:30]


def extract_python_outline(code: str) -> List[Dict[str, Any]]:
    outline: List[Dict[str, Any]] = []
    try:
        tree = ast.parse(code)
    except Exception:
        return outline
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [
                {"name": n.name, "line": n.lineno}
                for n in node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            outline.append({
                "kind": "class",
                "name": node.name,
                "line": node.lineno,
                "end_line": getattr(node, "end_lineno", node.lineno),
                "methods": methods,
            })
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args]
            outline.append({
                "kind": "async def" if isinstance(node, ast.AsyncFunctionDef) else "def",
                "name": node.name,
                "args": ", ".join(args),
                "line": node.lineno,
                "end_line": getattr(node, "end_lineno", node.lineno),
            })
    return outline


def list_workspace_files() -> List[Dict[str, Any]]:
    ensure_workspace()
    items: List[Dict[str, Any]] = []
    for p in sorted(WORKSPACE_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(WORKSPACE_DIR).as_posix()
        if is_skipped_path(rel):
            continue
        size = p.stat().st_size
        ext = p.suffix.lower()
        lines = 0
        syntax_ok = True
        syntax_error = None
        if not is_image_file(rel):
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
                lines = text.count("\n") + (1 if text else 0)
                if is_python_file(rel):
                    chk = check_python_syntax(text, rel)
                    syntax_ok = chk["ok"]
                    syntax_error = f"Dòng {chk['line']}: {chk['error']}" if not chk["ok"] else None
            except Exception:
                pass
        items.append({
            "path": rel,
            "name": p.name,
            "size": size,
            "lines": lines,
            "ext": ext,
            "is_python": is_python_file(rel),
            "is_image": is_image_file(rel),
            "syntax_ok": syntax_ok,
            "syntax_error": syntax_error,
            "can_undo": bool(UNDO_HISTORY.get(rel)),
        })
    return items


def push_undo(rel_path: str, old_content: str) -> None:
    stack = UNDO_HISTORY.setdefault(rel_path, [])
    if stack and stack[-1] == old_content:
        return
    stack.append(old_content)
    if len(stack) > 15:
        stack.pop(0)


def add_line_numbers(text: str, start_line: int = 1, end_line: Optional[int] = None) -> Tuple[str, int, int, int]:
    all_lines = text.splitlines()
    total = len(all_lines)
    if total == 0:
        return "(file rỗng)", 0, 0, 0
    s = max(1, start_line)
    e = total if end_line is None else min(total, max(s, end_line))
    slice_lines = all_lines[s - 1 : e]
    width = max(3, len(str(e)))
    formatted = "\n".join(f"{str(i).rjust(width)} | {line}" for i, line in enumerate(slice_lines, start=s))
    return formatted, s, e, total


def compute_diff_stats(old_text: str, new_text: str, filename: str) -> Dict[str, Any]:
    diff_lines = list(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
            lineterm="",
            n=3,
        )
    )
    added = sum(1 for l in diff_lines if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff_lines if l.startswith("-") and not l.startswith("---"))
    changed_lines: List[int] = []
    cur_new_line = 0
    for l in diff_lines:
        if l.startswith("@@"):
            m = re.search(r"\+(\d+)", l)
            if m:
                cur_new_line = int(m.group(1))
        elif l.startswith("+") and not l.startswith("+++"):
            changed_lines.append(cur_new_line)
            cur_new_line += 1
        elif l.startswith("-") and not l.startswith("---"):
            continue
        elif not l.startswith(("---", "+++")):
            cur_new_line += 1
    return {
        "diff": "\n".join(diff_lines),
        "added": added,
        "removed": removed,
        "changed_lines": changed_lines[:200],
    }


def apply_surgical_edits(original: str, edits: List[Dict[str, Any]]) -> Tuple[str, Optional[str], List[Dict[str, Any]]]:
    """
    Apply surgical patches WITHOUT rewriting the entire file.
    Each edit supports either:
      - {"old_str": "...", "new_str": "..."} (exact match, then trailing-whitespace-tolerant match)
      - {"start_line": int, "end_line": int, "new_content": "..."} (1-indexed inclusive)
    Atomic: returns (new_text, error_msg, applied_summary).
    """
    if not edits:
        return original, "Danh sách edits rỗng.", []

    # Normalize CRLF internally while remembering original newline style
    has_crlf = "\r\n" in original
    working = original.replace("\r\n", "\n")
    applied_summary: List[Dict[str, Any]] = []

    for idx, edit in enumerate(edits, start=1):
        old_str = edit.get("old_str")
        new_str = edit.get("new_str")
        start_line = edit.get("start_line")
        end_line = edit.get("end_line")
        new_content = edit.get("new_content")

        if old_str is not None and new_str is not None:
            old_norm = str(old_str).replace("\r\n", "\n")
            new_norm = str(new_str).replace("\r\n", "\n")
            if old_norm == "":
                return original, f"Edit #{idx}: old_str không được rỗng. Hãy dùng dòng ngữ cảnh để chèn chính xác.", []

            count = working.count(old_norm)
            if count == 1:
                pos = working.find(old_norm)
                line_start = working[:pos].count("\n") + 1
                line_end = line_start + max(0, old_norm.count("\n"))
                working = working[:pos] + new_norm + working[pos + len(old_norm) :]
                applied_summary.append({
                    "index": idx,
                    "method": "exact_replace",
                    "start_line": line_start,
                    "end_line": line_end,
                    "removed_lines": old_norm.splitlines().__len__(),
                    "added_lines": new_norm.splitlines().__len__(),
                })
                continue
            elif count > 1:
                return (
                    original,
                    f"Edit #{idx}: old_str xuất hiện {count} lần (không duy nhất). Hãy thêm 2-3 dòng xung quanh để khớp đúng 1 vị trí.",
                    [],
                )

            # Fallback: trailing-whitespace tolerant line match
            w_lines = working.split("\n")
            o_lines = old_norm.split("\n")
            # Strip a single trailing empty element if AI added trailing newline
            if o_lines and o_lines[-1] == "" and len(o_lines) > 1:
                o_lines = o_lines[:-1]
            matches = []
            for i in range(0, len(w_lines) - len(o_lines) + 1):
                if all(w_lines[i + j].rstrip() == o_lines[j].rstrip() for j in range(len(o_lines))):
                    matches.append(i)
            if len(matches) == 1:
                m_idx = matches[0]
                replacement_lines = new_norm.split("\n")
                if new_norm.endswith("\n") and replacement_lines and replacement_lines[-1] == "":
                    replacement_lines = replacement_lines[:-1]
                w_lines = w_lines[:m_idx] + replacement_lines + w_lines[m_idx + len(o_lines) :]
                working = "\n".join(w_lines)
                applied_summary.append({
                    "index": idx,
                    "method": "trimmed_replace",
                    "start_line": m_idx + 1,
                    "end_line": m_idx + len(o_lines),
                    "removed_lines": len(o_lines),
                    "added_lines": len(replacement_lines),
                })
                continue
            elif len(matches) > 1:
                return (
                    original,
                    f"Edit #{idx}: old_str (sau khi bỏ khoảng trắng cuối) khớp {len(matches)} vị trí. Hãy thêm ngữ cảnh.",
                    [],
                )
            else:
                preview_snip = old_norm.splitlines()[0][:80] if old_norm.splitlines() else old_norm[:80]
                return (
                    original,
                    f"Edit #{idx}: Không tìm thấy đoạn code bắt đầu bằng `{preview_snip}`. Hãy gọi open_file để xem lại đúng nội dung & thụt lề.",
                    [],
                )

        elif start_line is not None and end_line is not None and new_content is not None:
            s_idx = int(start_line)
            e_idx = int(end_line)
            w_lines = working.split("\n")
            if s_idx < 1 or e_idx < s_idx or s_idx > len(w_lines) + 1:
                return original, f"Edit #{idx}: Phạm vi dòng {s_idx}-{e_idx} không hợp lệ (file có {len(w_lines)} dòng).", []
            rep_lines = str(new_content).replace("\r\n", "\n").split("\n")
            w_lines = w_lines[: s_idx - 1] + rep_lines + w_lines[e_idx:]
            working = "\n".join(w_lines)
            applied_summary.append({
                "index": idx,
                "method": "line_range",
                "start_line": s_idx,
                "end_line": e_idx,
                "removed_lines": max(0, e_idx - s_idx + 1),
                "added_lines": len(rep_lines),
            })
        else:
            return original, f"Edit #{idx}: Thiếu (old_str, new_str) hoặc (start_line, end_line, new_content).", []

    if has_crlf:
        working = working.replace("\n", "\r\n")
    return working, None, applied_summary


def strip_common_zip_prefix(names: List[str]) -> str:
    """If all files inside a ZIP live under a single root folder, strip that prefix cleanly."""
    clean_names = [n.replace("\\", "/") for n in names if not n.endswith("/") and not is_skipped_path(n)]
    if not clean_names:
        return ""
    first_parts = [n.split("/")[0] for n in clean_names if "/" in n]
    if len(first_parts) == len(clean_names) and len(set(first_parts)) == 1:
        return first_parts[0] + "/"
    return ""


def parse_api_credentials(
    x_meoai_key: Optional[str] = None,
    x_meoai_base_url: Optional[str] = None,
) -> Tuple[str, str]:
    key = (x_meoai_key or "").strip() or DEFAULT_API_KEY
    base = ((x_meoai_base_url or "").strip() or DEFAULT_BASE_URL).rstrip("/")
    return base, key


def mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 12:
        return key[:3] + "..." + key[-2:]
    return key[:12] + "••••••" + key[-4:]


def store_chat_attachment(data: Dict[str, Any]) -> str:
    att_id = uuid.uuid4().hex[:12]
    data["id"] = att_id
    data["created_at"] = time.time()
    CHAT_ATTACHMENTS[att_id] = data
    CHAT_ATTACHMENTS.move_to_end(att_id)
    while len(CHAT_ATTACHMENTS) > MAX_CHAT_ATTACHMENTS:
        CHAT_ATTACHMENTS.popitem(last=False)
    return att_id


def safe_run_python_subprocess(rel_path: str, timeout: int = 12) -> Dict[str, Any]:
    norm, target = safe_resolve(rel_path)
    if not target.exists():
        return {"ok": False, "stdout": "", "stderr": f"Không tìm thấy file: {norm}", "returncode": 1, "duration_ms": 0}
    if not is_python_file(norm):
        return {"ok": False, "stdout": "", "stderr": f"Chỉ hỗ trợ thực thi file Python (.py): {norm}", "returncode": 1, "duration_ms": 0}

    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, "-u", str(target)],
            cwd=str(WORKSPACE_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
        )
        duration_ms = int((time.perf_counter() - t0) * 1000)
        stdout = proc.stdout[:30000]
        stderr = proc.stderr[:30000]
        if len(proc.stdout) > 30000:
            stdout += "\n... (đã cắt bớt output > 30KB)"
        if len(proc.stderr) > 30000:
            stderr += "\n... (đã cắt bớt stderr > 30KB)"
        return {
            "ok": proc.returncode == 0,
            "stdout": stdout,
            "stderr": stderr,
            "returncode": proc.returncode,
            "duration_ms": duration_ms,
        }
    except subprocess.TimeoutExpired:
        duration_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "ok": False,
            "stdout": "",
            "stderr": f"Timeout: Script chạy quá {timeout} giây (có thể chứa vòng lặp vô hạn hoặc server uvicorn blocking).",
            "returncode": 124,
            "duration_ms": duration_ms,
        }
    except Exception as exc:
        duration_ms = int((time.perf_counter() - t0) * 1000)
        return {"ok": False, "stdout": "", "stderr": str(exc), "returncode": 1, "duration_ms": duration_ms}


def detect_preview_content(stdout: str, stderr: str) -> Dict[str, Any]:
    s = (stdout or "").strip()
    if not s:
        return {"kind": "text", "content": stderr or "(Không có output)"}
    # Detect HTML embedded in stdout
    html_match = re.search(r"(<!DOCTYPE html[\s\S]*?</html>|<html[\s\S]*?</html>)", s, re.IGNORECASE)
    if html_match:
        return {"kind": "html", "content": html_match.group(1), "raw_stdout": stdout}
    # Try JSON
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            parsed = json.loads(s)
            return {"kind": "json", "content": json.dumps(parsed, ensure_ascii=False, indent=2), "raw_stdout": stdout}
        except Exception:
            pass
    # Detect simple HTML snippet
    if re.search(r"<(div|h1|h2|table|form|section|p|style)\b[^>]*>", s, re.IGNORECASE) and "</" in s:
        return {"kind": "html", "content": f"<!DOCTYPE html><html><body style='font-family:sans-serif;background:#070b14;color:#e2e8f0;padding:16px'>{s}</body></html>", "raw_stdout": stdout}
    return {"kind": "text", "content": stdout}


# ============================================================
# STARTUP
# ============================================================
@app.on_event("startup")
async def on_startup():
    ensure_workspace(seed_if_empty=True)


# ============================================================
# CORE ROUTES (FLAT SERVING)
# ============================================================

# ============================================================
# EMBEDDED FRONTEND UI (INDEX_HTML)
# ============================================================
INDEX_HTML = r"""<!DOCTYPE html>
<html lang="vi" class="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no, viewport-fit=cover">
    <title>HuyDaiXuCoderPython — AI IDE Python 3 Cột</title>
    <meta name="description" content="HuyDaiXuCoderPython — IDE Python tích hợp AI meoai.top hỗ trợ đọc ZIP, upload file, sửa đúng dòng (surgical patch), Preview & Full Code.">
    <!-- Tailwind CSS -->
    <script src="https://cdn.tailwindcss.com"></script>
    <!-- Google Fonts -->
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <!-- Marked.js -->
    <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
    <!-- Highlight.js -->
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/tokyo-night-dark.min.css">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/languages/python.min.js"></script>

    <script>
        tailwind.config = {
            darkMode: 'class',
            theme: {
                extend: {
                    fontFamily: {
                        sans: ['Inter', 'sans-serif'],
                        mono: ['JetBrains Mono', 'monospace'],
                    }
                }
            }
        }
    </script>

    <style>
        :root {
            --cyan: #06b6d4;
            --purple: #a855f7;
            --emerald: #10b981;
            --bg-dark: #070b14;
            --panel-bg: rgba(12, 18, 32, 0.82);
            --border-subtle: rgba(255, 255, 255, 0.08);
        }

        * {
            box-sizing: border-box;
            -webkit-tap-highlight-color: transparent;
        }

        html, body {
            position: fixed;
            inset: 0;
            width: 100vw;
            height: 100dvh;
            margin: 0;
            padding: 0;
            overflow: hidden;
            overscroll-behavior: none;
            -webkit-text-size-adjust: 100%;
            touch-action: manipulation;
        }

        body {
            background-color: var(--bg-dark);
            color: #e2e8f0;
            font-family: 'Inter', sans-serif;
            background-image:
                radial-gradient(ellipse 55% 45% at 10% 0%, rgba(6, 182, 212, 0.16), transparent 60%),
                radial-gradient(ellipse 50% 45% at 90% 0%, rgba(168, 85, 247, 0.14), transparent 60%),
                radial-gradient(ellipse 45% 40% at 50% 100%, rgba(16, 185, 129, 0.07), transparent 60%);
        }

        .bg-grid {
            background-image:
                linear-gradient(to right, rgba(255,255,255,0.024) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(255,255,255,0.024) 1px, transparent 1px);
            background-size: 32px 32px;
        }

        input, textarea, select {
            font-size: 16px;
        }
        @media (min-width: 768px) {
            input, textarea, select {
                font-size: 11px;
            }
        }

        .glass-panel {
            background: var(--panel-bg);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border: 1px solid var(--border-subtle);
        }

        .neon-cyan { box-shadow: 0 0 18px -4px rgba(6, 182, 212, 0.45); }
        .neon-purple { box-shadow: 0 0 18px -4px rgba(168, 85, 247, 0.45); }

        .ide-grid {
            display: grid;
            grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) minmax(0, 1fr);
            height: calc(100dvh - 38px);
            width: 100vw;
            overflow: hidden;
        }

        @media (max-width: 767px) {
            .ide-grid.mobile-single {
                height: calc(100dvh - 72px);
                grid-template-columns: minmax(0, 1fr);
            }
            .ide-grid.mobile-3col {
                height: calc(100dvh - 72px);
                grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) minmax(0, 1fr);
            }
            .ide-col.mobile-hidden {
                display: none !important;
            }
        }

        ::-webkit-scrollbar { width: 4px; height: 4px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.25); border-radius: 9999px; }
        ::-webkit-scrollbar-thumb:hover { background: rgba(6, 182, 212, 0.55); }
        .no-scrollbar::-webkit-scrollbar { display: none; }
        .no-scrollbar { -ms-overflow-style: none; scrollbar-width: none; }

        .editor-textarea {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px !important;
            line-height: 1.55;
            tab-size: 4;
            caret-color: #22d3ee;
        }

        .line-numbers {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            line-height: 1.55;
            user-select: none;
        }

        .line-num-row {
            padding: 0 6px 0 4px;
            min-height: 1.55em;
            height: 1.55em;
            display: block;
        }

        .line-num-row.line-changed {
            background: rgba(16, 185, 129, 0.28);
            color: #6ee7b7;
            border-left: 2px solid #10b981;
            font-weight: 600;
        }

        .line-num-row.line-error {
            background: rgba(244, 63, 94, 0.30);
            color: #fda4af;
            border-left: 2px solid #f43f5e;
            font-weight: 600;
        }

        /* Diff Styling */
        .diff-line {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            line-height: 1.5;
            white-space: pre;
            padding: 0 8px;
            display: block;
        }
        .diff-add { background: rgba(16, 185, 129, 0.16); color: #86efac; }
        .diff-del { background: rgba(244, 63, 94, 0.16); color: #fda4af; }
        .diff-hunk { background: rgba(6, 182, 212, 0.14); color: #67e8f9; font-weight: 600; padding: 2px 8px; margin-top: 2px; }
        .diff-meta { color: #94a3b8; font-weight: 600; padding: 2px 8px; }
        .diff-ctx { color: #cbd5e1; }

        /* Full Code Viewer */
        .fullcode-pre {
            margin: 0;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            line-height: 1.55;
        }
        .fullcode-pre code {
            background: transparent !important;
            padding: 0 !important;
            font-family: 'JetBrains Mono', monospace;
        }

        /* Markdown inside AI Chat */
        .markdown-body p { margin-bottom: 0.45rem; line-height: 1.55; }
        .markdown-body p:last-child { margin-bottom: 0; }
        .markdown-body ul, .markdown-body ol { padding-left: 1.2rem; margin-bottom: 0.45rem; }
        .markdown-body ul { list-style-type: disc; }
        .markdown-body ol { list-style-type: decimal; }
        .markdown-body strong { color: #f8fafc; font-weight: 600; }
        .markdown-body h1, .markdown-body h2, .markdown-body h3 { color: #e2e8f0; font-weight: 700; margin: 0.5rem 0 0.25rem; }
        .markdown-body code:not(pre code) {
            background: rgba(6, 182, 212, 0.14);
            color: #67e8f9;
            padding: 0.08rem 0.3rem;
            border-radius: 0.3rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.88em;
        }
        .markdown-body pre {
            margin: 0.45rem 0;
            border-radius: 0.55rem;
            overflow: hidden;
            border: 1px solid rgba(255, 255, 255, 0.1);
            background: #060911 !important;
        }
        .markdown-body pre code {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            padding: 0.65rem 0.75rem !important;
            display: block;
            overflow-x: auto;
        }
        .markdown-body table { width: 100%; border-collapse: collapse; margin: 0.4rem 0; font-size: 11px; }
        .markdown-body th, .markdown-body td { border: 1px solid rgba(255,255,255,0.12); padding: 4px 8px; }
        .markdown-body th { background: rgba(255,255,255,0.06); }

        @keyframes dotPulse {
            0%, 80%, 100% { transform: scale(0.6); opacity: 0.35; }
            40% { transform: scale(1); opacity: 1; }
        }
        .dot-pulse { animation: dotPulse 1.3s infinite ease-in-out both; }
        .dot-pulse:nth-child(2) { animation-delay: 0.15s; }
        .dot-pulse:nth-child(3) { animation-delay: 0.3s; }

        @keyframes slideUp {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .toast-anim { animation: slideUp 0.2s ease forwards; }

        .drop-active {
            outline: 2px dashed #22d3ee;
            outline-offset: -4px;
            background: rgba(6, 182, 212, 0.08) !important;
        }
    </style>
</head>
<body class="w-screen flex flex-col bg-grid overflow-hidden">

    <!-- =================================================== -->
    <!-- TOP GLOBAL BAR (38px)                               -->
    <!-- =================================================== -->
    <header class="h-[38px] px-2 glass-panel border-b border-white/10 flex items-center justify-between gap-1.5 shrink-0 z-30">
        <!-- Brand -->
        <div class="flex items-center gap-1.5 min-w-0">
            <div class="w-6 h-6 rounded-md bg-gradient-to-br from-cyan-500/25 to-emerald-500/25 border border-cyan-400/40 flex items-center justify-center neon-cyan shrink-0">
                <svg class="w-3.5 h-3.5 text-cyan-300" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M16 18l6-6-6-6"/><path d="M8 6l-6 6 6 6"/>
                </svg>
            </div>
            <div class="flex items-center gap-1.5 min-w-0">
                <span class="font-extrabold text-[11.5px] tracking-tight bg-gradient-to-r from-cyan-300 via-sky-200 to-purple-300 bg-clip-text text-transparent truncate">
                    HuyDaiXuCoderPython
                </span>
                <span class="hidden sm:inline-block text-[9px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 shrink-0">
                    VIP v7.0 LIVE
                </span>
            </div>
        </div>

        <!-- Center Status Pill -->
        <div class="hidden lg:flex items-center gap-2 px-2.5 py-0.5 rounded-full bg-white/[0.04] border border-white/10 text-[10px] font-mono text-slate-300">
            <span class="flex items-center gap-1 text-emerald-400">
                <span class="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse"></span>
                meoai.top
            </span>
            <span class="text-white/15">|</span>
            <span>Py <strong id="top-pyver" class="text-cyan-300">3.12</strong></span>
            <span class="text-white/15">|</span>
            <span>Files: <strong id="top-files-count" class="text-purple-300">0</strong></span>
            <span class="text-white/15">|</span>
            <span id="top-syntax-badge" class="text-emerald-300">AST OK</span>
        </div>

        <!-- Right Quick Controls -->
        <div class="flex items-center gap-1 shrink-0">
            <button onclick="openNewFileModal()" title="Tạo file Python mới" class="px-2 py-1 rounded bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/40 text-cyan-200 text-[10px] font-semibold flex items-center gap-1">
                <svg class="w-3 h-3" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M12 5v14M5 12h14"/></svg>
                <span class="hidden sm:inline">File</span>
            </button>
            <button onclick="openUploadModal()" title="Upload file Python hoặc ZIP vào Workspace" class="px-2 py-1 rounded bg-purple-500/20 hover:bg-purple-500/30 border border-purple-400/40 text-purple-200 text-[10px] font-semibold flex items-center gap-1">
                <svg class="w-3 h-3" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
                <span class="hidden sm:inline">ZIP/PY</span>
            </button>
            <button onclick="downloadWorkspaceZip()" title="Tải toàn bộ workspace dạng .zip" class="p-1 rounded bg-white/5 hover:bg-white/10 border border-white/10 text-amber-300">
                <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
            </button>
            <button onclick="openSettingsModal()" title="Cài đặt meoai.top API Key & Workspace" class="p-1 rounded bg-white/5 hover:bg-white/10 border border-white/10 text-slate-300 hover:text-cyan-300">
                <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
            </button>
            <button onclick="resetLayout()" title="Khôi phục chia đều 3 cột" class="hidden md:flex p-1 rounded bg-white/5 hover:bg-white/10 border border-white/10 text-slate-300 hover:text-cyan-300">
                <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><line x1="9" y1="3" x2="9" y2="21"/><line x1="15" y1="3" x2="15" y2="21"/></svg>
            </button>
        </div>
    </header>

    <!-- MOBILE COLUMN SWITCHER (<768px only) -->
    <nav id="mobile-nav" class="flex md:hidden h-[34px] px-2 items-center justify-between gap-1 bg-black/50 border-b border-white/10 shrink-0 z-20">
        <button data-mcol="col-left" onclick="setMobileView('col-left')" class="mcol-btn flex-1 py-1 rounded text-[10.5px] font-semibold bg-white/5 text-slate-400">Code</button>
        <button data-mcol="col-mid" onclick="setMobileView('col-mid')" class="mcol-btn flex-1 py-1 rounded text-[10.5px] font-semibold bg-white/5 text-slate-400">Preview/Term</button>
        <button data-mcol="col-right" onclick="setMobileView('col-right')" class="mcol-btn flex-1 py-1 rounded text-[10.5px] font-semibold bg-cyan-500/20 text-cyan-200 border border-cyan-400/40">AI Chat</button>
        <button data-mcol="all" onclick="setMobileView('all')" class="mcol-btn px-2 py-1 rounded text-[10px] font-mono bg-white/5 text-slate-400">3 Cột</button>
    </nav>

    <!-- =================================================== -->
    <!-- MAIN 3-COLUMN IDE GRID (1fr 1fr 1fr)                -->
    <!-- =================================================== -->
    <main id="ide-grid" class="ide-grid mobile-single">

        <!-- ================================================= -->
        <!-- CỘT 1 (TRÁI): FILE EXPLORER + SURGICAL EDITOR     -->
        <!-- ================================================= -->
        <section id="col-left" class="ide-col mobile-hidden glass-panel border-r border-white/10 flex flex-col h-full min-w-0 overflow-hidden" ondragover="onLeftDragOver(event)" ondragleave="onLeftDragLeave(event)" ondrop="onLeftDrop(event)">
            <!-- Header -->
            <div class="h-9 px-2 border-b border-white/10 flex items-center justify-between gap-1 shrink-0 bg-white/[0.02]">
                <div class="flex items-center gap-1 min-w-0">
                    <button id="left-tab-split" onclick="switchLeftMode('split')" class="px-1.5 py-0.5 rounded text-[10.5px] font-semibold bg-cyan-500/20 text-cyan-300 border border-cyan-400/30">
                        Files
                    </button>
                    <button id="left-tab-editor" onclick="switchLeftMode('editor')" class="px-1.5 py-0.5 rounded text-[10.5px] font-semibold text-slate-400 hover:text-white border border-transparent">
                        Editor
                    </button>
                    <button id="left-tab-outline" onclick="switchLeftMode('outline')" class="px-1.5 py-0.5 rounded text-[10.5px] font-semibold text-slate-400 hover:text-white border border-transparent">
                        Outline
                    </button>
                </div>
                <div class="flex items-center gap-0.5 shrink-0">
                    <button onclick="openNewFileModal()" title="Tạo file mới" class="p-1 rounded hover:bg-white/10 text-slate-300 hover:text-cyan-300">
                        <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="12" y1="18" x2="12" y2="12"/><line x1="9" y1="15" x2="15" y2="15"/></svg>
                    </button>
                    <button onclick="openUploadModal()" title="Upload .py hoặc .zip" class="p-1 rounded hover:bg-white/10 text-slate-300 hover:text-emerald-300">
                        <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
                    </button>
                    <button onclick="refreshFiles()" title="Làm mới danh sách" class="p-1 rounded hover:bg-white/10 text-slate-300 hover:text-purple-300">
                        <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>
                    </button>
                </div>
            </div>

            <!-- File Search + Explorer -->
            <div id="left-tree-wrap" class="flex flex-col max-h-[38%] min-h-[100px] border-b border-white/10 shrink-0">
                <div class="px-2 py-1 border-b border-white/5 flex items-center gap-1.5">
                    <div class="relative flex-1">
                        <svg class="w-3 h-3 text-slate-500 absolute left-2 top-1/2 -translate-y-1/2" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
                        <input id="file-search" type="text" oninput="renderFileTree()" placeholder="Tìm file Python..."
                            class="w-full bg-white/[0.04] border border-white/10 rounded pl-6 pr-2 py-0.5 text-[11px] text-slate-200 placeholder-slate-500 outline-none focus:border-cyan-400/60">
                    </div>
                    <span id="ws-mode-chip" class="text-[9px] font-mono px-1.5 py-0.5 rounded bg-white/5 text-slate-400 border border-white/10 shrink-0">WS</span>
                </div>
                <div id="left-tree-view" class="flex-1 overflow-y-auto p-1.5 space-y-0.5 text-[11px] select-none"></div>
            </div>

            <!-- Outline View (hidden by default) -->
            <div id="left-outline-view" class="hidden flex-1 overflow-y-auto p-2 space-y-1 text-[11px] font-mono bg-[#060911]/80"></div>

            <!-- Surgical Code Editor -->
            <div id="left-editor-view" class="flex-1 flex flex-col min-h-0 bg-[#060911]/95">
                <!-- Editor Tab Bar -->
                <div class="min-h-[32px] px-2 py-1 border-b border-white/10 flex flex-wrap items-center justify-between gap-1 bg-white/[0.02] shrink-0">
                    <div class="flex items-center gap-1.5 min-w-0">
                        <span id="active-file-dot" class="w-2 h-2 rounded-full bg-emerald-400 shrink-0"></span>
                        <span id="active-file-name" class="font-mono text-[11px] font-semibold text-cyan-200 truncate">main.py</span>
                        <span id="dirty-indicator" class="hidden text-[10px] text-amber-300 font-bold" title="Chưa lưu">●</span>
                        <span id="editor-syntax-pill" class="hidden sm:inline-block text-[9px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 shrink-0">OK</span>
                    </div>
                    <div class="flex items-center gap-1 shrink-0">
                        <button id="undo-btn" onclick="undoActiveFile()" disabled title="Hoàn tác bản vá gần nhất" class="px-1.5 py-0.5 rounded bg-amber-500/15 hover:bg-amber-500/25 disabled:opacity-30 border border-amber-500/30 text-amber-300 text-[10px] font-semibold">
                            ↶ Hoàn tác
                        </button>
                        <button onclick="saveActiveFile()" title="Lưu (Ctrl+S)" class="px-1.5 py-0.5 rounded bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/30 text-emerald-300 text-[10px] font-semibold">
                            Lưu
                        </button>
                        <button onclick="runActiveFile()" title="Chạy Python (Ctrl+Enter)" class="px-1.5 py-0.5 rounded bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/40 text-cyan-200 text-[10px] font-semibold">
                            ▶ Chạy
                        </button>
                        <button onclick="openPreviewForActive()" title="Xem Preview" class="px-1.5 py-0.5 rounded bg-purple-500/20 hover:bg-purple-500/30 border border-purple-400/40 text-purple-200 text-[10px] font-semibold">
                            Preview
                        </button>
                    </div>
                </div>

                <!-- Syntax error banner -->
                <div id="syntax-error-bar" class="hidden px-2 py-1 bg-rose-500/15 border-b border-rose-500/30 text-[10.5px] font-mono text-rose-300 flex items-center justify-between gap-2 shrink-0">
                    <span id="syntax-error-text" class="truncate"></span>
                    <button onclick="askAIToFixSyntax()" class="px-1.5 py-0.5 rounded bg-rose-500/25 hover:bg-rose-500/40 text-white text-[9.5px] shrink-0">Sửa bằng AI</button>
                </div>

                <!-- Patch highlight banner -->
                <div id="patch-banner" class="hidden px-2 py-1 bg-emerald-500/15 border-b border-emerald-500/30 text-[10px] font-mono text-emerald-200 flex items-center justify-between gap-2 shrink-0">
                    <span id="patch-banner-text" class="truncate"></span>
                    <div class="flex items-center gap-1 shrink-0">
                        <button onclick="switchMidTab('diff')" class="px-1.5 py-0.5 rounded bg-emerald-500/25 hover:bg-emerald-500/40 text-white text-[9.5px]">Xem Diff</button>
                        <button onclick="clearPatchHighlight()" class="px-1 text-slate-300 hover:text-white">×</button>
                    </div>
                </div>

                <!-- Image preview inside editor area if user clicks an image -->
                <div id="editor-image-box" class="hidden flex-1 items-center justify-center p-4 overflow-auto">
                    <img id="editor-image-el" src="" alt="Preview" class="max-w-full max-h-full rounded-lg border border-white/10">
                </div>

                <!-- Textarea + line numbers -->
                <div id="editor-code-box" class="flex-1 flex overflow-hidden relative">
                    <div id="editor-lines" class="line-numbers py-2.5 text-right text-slate-600 bg-white/[0.015] border-r border-white/5 shrink-0 min-w-[40px] overflow-hidden"></div>
                    <textarea id="code-editor" spellcheck="false" autocomplete="off" autocorrect="off" autocapitalize="off"
                        oninput="onEditorInput()" onscroll="syncEditorScroll()"
                        class="editor-textarea flex-1 bg-transparent text-slate-200 p-2.5 outline-none resize-none whitespace-pre overflow-auto"></textarea>
                </div>

                <!-- Editor Status Bar -->
                <div class="h-6 px-2.5 border-t border-white/5 bg-white/[0.02] flex items-center justify-between text-[10px] font-mono text-slate-400 shrink-0">
                    <span id="editor-meta">0 dòng • 0 B</span>
                    <div class="flex items-center gap-2">
                        <button onclick="openFullCodeView('file')" class="text-cyan-300 hover:underline">Full Code</button>
                        <span class="text-white/15">|</span>
                        <span id="editor-cursor">Ln 1, Col 1</span>
                    </div>
                </div>
            </div>
        </section>

        <!-- ================================================= -->
        <!-- CỘT 2 (GIỮA): TERMINAL / DIFF / PREVIEW / FULL    -->
        <!-- ================================================= -->
        <section id="col-mid" class="ide-col mobile-hidden glass-panel border-r border-white/10 flex flex-col h-full min-w-0 overflow-hidden bg-[#05080f]/95">
            <!-- Header Tabs -->
            <div class="h-9 px-2 border-b border-white/10 flex items-center justify-between gap-1 shrink-0 bg-white/[0.02]">
                <div class="flex items-center gap-1 overflow-x-auto no-scrollbar">
                    <button onclick="switchMidTab('preview')" data-mid="preview" class="mid-tab whitespace-nowrap px-2 py-0.5 rounded text-[10.5px] font-semibold bg-white/10 text-cyan-300 border border-cyan-400/30">
                        Preview
                    </button>
                    <button onclick="switchMidTab('fullcode')" data-mid="fullcode" class="mid-tab whitespace-nowrap px-2 py-0.5 rounded text-[10.5px] font-semibold text-slate-400 hover:text-white border border-transparent">
                        Full Code
                    </button>
                    <button onclick="switchMidTab('diff')" data-mid="diff" class="mid-tab whitespace-nowrap px-2 py-0.5 rounded text-[10.5px] font-semibold text-slate-400 hover:text-white border border-transparent flex items-center gap-1">
                        Diff
                        <span id="diff-badge" class="hidden text-[9px] px-1 rounded bg-emerald-500/25 text-emerald-300">0</span>
                    </button>
                    <button onclick="switchMidTab('terminal')" data-mid="terminal" class="mid-tab whitespace-nowrap px-2 py-0.5 rounded text-[10.5px] font-semibold text-slate-400 hover:text-white border border-transparent">
                        Terminal
                    </button>
                </div>

                <div class="flex items-center gap-1 shrink-0">
                    <button onclick="openCurrentMidFullscreen()" title="Mở toàn màn hình" class="p-1 rounded hover:bg-white/10 text-slate-300 hover:text-cyan-300">
                        <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/></svg>
                    </button>
                </div>
            </div>

            <!-- MID TAB 1: PREVIEW -->
            <div id="mid-panel-preview" class="flex-1 flex flex-col min-h-0 overflow-hidden">
                <div class="h-8 px-2 border-b border-white/5 bg-white/[0.015] flex items-center justify-between gap-1 shrink-0">
                    <div class="flex items-center gap-1.5 min-w-0 text-[10px] font-mono">
                        <span id="preview-kind-badge" class="px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-300 border border-cyan-400/30">READY</span>
                        <span id="preview-file-label" class="text-slate-300 truncate">main.py</span>
                        <span id="preview-time-label" class="text-slate-500 shrink-0"></span>
                    </div>
                    <div class="flex items-center gap-1 shrink-0">
                        <button onclick="setPreviewWidth('full')" id="pv-btn-full" class="px-1.5 py-0.5 rounded bg-white/10 text-[9.5px] text-cyan-200">Desktop</button>
                        <button onclick="setPreviewWidth('mobile')" id="pv-btn-mobile" class="px-1.5 py-0.5 rounded bg-white/5 text-[9.5px] text-slate-400">Mobile</button>
                        <button onclick="openPreviewForActive()" class="px-2 py-0.5 rounded bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/30 text-emerald-300 text-[10px] font-semibold">
                            ↻ Chạy Preview
                        </button>
                    </div>
                </div>
                <div id="preview-route-bar" class="hidden px-2 py-1 border-b border-white/5 bg-black/40 flex items-center gap-1 overflow-x-auto no-scrollbar shrink-0">
                    <span class="text-[9.5px] font-mono text-slate-500 shrink-0">Route:</span>
                    <input id="preview-route-input" type="text" value="/" class="w-28 bg-white/5 border border-white/10 rounded px-1.5 py-0.5 text-[10px] font-mono text-cyan-200 outline-none focus:border-cyan-400"
                        onkeydown="if(event.key==='Enter') openPreviewForActive(false, this.value)">
                    <button onclick="openPreviewForActive(false, document.getElementById('preview-route-input').value)" class="px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-200 text-[9.5px] font-mono shrink-0">Go</button>
                    <div id="preview-route-chips" class="flex items-center gap-1"></div>
                </div>
                <div id="preview-stage" class="flex-1 overflow-auto bg-[#03060c] flex items-stretch justify-center p-2">
                    <div id="preview-empty" class="m-auto text-center space-y-2 max-w-xs px-4">
                        <div class="text-3xl">🐍</div>
                        <p class="text-xs font-semibold text-slate-200">Python Live Preview</p>
                        <p class="text-[11px] text-slate-400">Bấm <strong class="text-emerald-300">↻ Chạy Preview</strong> để xem HTML/Web, JSON, Markdown hoặc Output của file Python đang mở.</p>
                    </div>
                    <iframe id="preview-iframe" sandbox="allow-scripts" class="hidden w-full h-full bg-white rounded-lg border border-white/10"></iframe>
                    <pre id="preview-text" class="hidden w-full overflow-auto font-mono text-[11.5px] leading-relaxed p-3 rounded-lg bg-[#060911] border border-white/10 text-emerald-300 whitespace-pre-wrap"></pre>
                    <div id="preview-markdown" class="hidden w-full overflow-auto p-3 rounded-lg bg-[#080d18] border border-white/10 text-xs markdown-body"></div>
                    <div id="preview-image-wrap" class="hidden m-auto p-2"><img id="preview-img" src="" class="max-w-full max-h-[70vh] rounded-lg border border-white/10"></div>
                </div>
            </div>

            <!-- MID TAB 2: FULL CODE -->
            <div id="mid-panel-fullcode" class="hidden flex-1 flex flex-col min-h-0 overflow-hidden">
                <div class="h-8 px-2 border-b border-white/5 bg-white/[0.015] flex items-center justify-between gap-1 shrink-0">
                    <div class="flex items-center gap-1 min-w-0">
                        <button id="fc-scope-file" onclick="loadFullCode('file')" class="px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-200 border border-cyan-400/30 text-[10px] font-semibold">File này</button>
                        <button id="fc-scope-project" onclick="loadFullCode('project')" class="px-1.5 py-0.5 rounded bg-white/5 text-slate-400 hover:text-white border border-transparent text-[10px] font-semibold">Toàn bộ dự án</button>
                        <span id="fullcode-meta" class="hidden sm:inline text-[9.5px] font-mono text-slate-500 ml-1 truncate"></span>
                    </div>
                    <div class="flex items-center gap-1 shrink-0">
                        <button onclick="toggleFullCodeWrap()" id="fc-wrap-btn" class="px-1.5 py-0.5 rounded bg-white/5 hover:bg-white/10 text-[9.5px] text-slate-300">Wrap</button>
                        <button onclick="copyFullCode()" class="px-2 py-0.5 rounded bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/40 text-cyan-200 text-[10px] font-semibold">Copy</button>
                        <button onclick="downloadFullCodeFile()" class="px-1.5 py-0.5 rounded bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/30 text-amber-300 text-[10px] font-semibold">Tải</button>
                    </div>
                </div>
                <div id="fullcode-scroll" class="flex-1 overflow-auto bg-[#060911] p-2.5">
                    <pre class="fullcode-pre"><code id="fullcode-el" class="language-python"></code></pre>
                </div>
            </div>

            <!-- MID TAB 3: DIFF / BẢN VÁ -->
            <div id="mid-panel-diff" class="hidden flex-1 flex flex-col min-h-0 overflow-hidden">
                <div class="h-8 px-2 border-b border-white/5 bg-white/[0.015] flex items-center justify-between gap-1 shrink-0">
                    <div class="flex items-center gap-1.5 min-w-0 text-[10px] font-mono">
                        <span id="diff-file-label" class="text-cyan-300 font-semibold truncate">Chưa có bản vá</span>
                        <span id="diff-stats-label" class="text-slate-400 shrink-0"></span>
                    </div>
                    <div id="diff-actions" class="flex items-center gap-1 shrink-0"></div>
                </div>
                <div id="diff-body" class="flex-1 overflow-auto bg-[#060911] py-2">
                    <div class="p-6 text-center text-xs text-slate-500">
                        Khi bạn yêu cầu AI sửa code, bản vá chính xác từng dòng (không ghi đè cả file) sẽ hiển thị ở đây.
                    </div>
                </div>
            </div>

            <!-- MID TAB 4: TERMINAL -->
            <div id="mid-panel-terminal" class="hidden flex-1 flex flex-col min-h-0 overflow-hidden">
                <div class="h-8 px-2 border-b border-white/5 bg-white/[0.015] flex items-center justify-between gap-1 shrink-0">
                    <div class="flex items-center gap-1.5">
                        <span class="w-2 h-2 rounded-full bg-rose-500/80"></span>
                        <span class="w-2 h-2 rounded-full bg-amber-400/80"></span>
                        <span class="w-2 h-2 rounded-full bg-emerald-400/80"></span>
                        <span class="text-[10px] font-mono text-slate-400 ml-1">python-shell</span>
                    </div>
                    <div class="flex items-center gap-1 shrink-0">
                        <button onclick="promptPipInstall()" class="px-1.5 py-0.5 rounded bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/30 text-emerald-300 text-[9.5px] font-mono">+ pip</button>
                        <button onclick="runTerminalCmd('check')" class="px-1.5 py-0.5 rounded bg-purple-500/15 hover:bg-purple-500/25 text-purple-300 text-[9.5px] font-mono">check</button>
                        <button onclick="copyTerminalLogs()" class="px-1.5 py-0.5 rounded bg-white/5 hover:bg-white/10 text-slate-300 text-[9.5px]">Copy</button>
                        <button onclick="clearTerminal()" class="px-1.5 py-0.5 rounded bg-white/5 hover:bg-rose-500/20 text-slate-300 hover:text-rose-300 text-[9.5px]">Xóa</button>
                    </div>
                </div>
                <div id="terminal-output" class="flex-1 overflow-y-auto p-2.5 font-mono text-[11px] leading-relaxed space-y-0.5 select-text"></div>
                <div class="p-2 border-t border-white/10 bg-black/40 shrink-0">
                    <div class="flex items-center gap-1.5 font-mono text-[11.5px]">
                        <span class="text-emerald-400 shrink-0">py$</span>
                        <input id="terminal-input" type="text" autocomplete="off" spellcheck="false"
                            placeholder="pip install flask requests, python main.py, check, ls, help..."
                            class="flex-1 bg-transparent text-cyan-200 placeholder-slate-600 outline-none">
                    </div>
                </div>
            </div>

            <!-- Mid Footer Status -->
            <div class="h-6 px-2.5 border-t border-white/5 bg-white/[0.02] flex items-center justify-between text-[10px] font-mono text-slate-400 shrink-0">
                <span class="flex items-center gap-1.5">
                    <span class="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
                    UTF-8 • Python Sandbox
                </span>
                <span id="mid-status-text" class="text-cyan-400 truncate max-w-[160px]">Sẵn sàng</span>
            </div>
        </section>

        <!-- ================================================= -->
        <!-- CỘT 3 (PHẢI): HUYDAIXU AI (MEOAI.TOP AGENT)       -->
        <!-- ================================================= -->
        <section id="col-right" class="ide-col glass-panel flex flex-col h-full min-w-0 overflow-hidden"
            ondragover="onChatDragOver(event)" ondragleave="onChatDragLeave(event)" ondrop="onChatDrop(event)">
            <!-- AI Header -->
            <div class="h-9 px-2 border-b border-white/10 flex items-center justify-between gap-1.5 shrink-0 bg-white/[0.02]">
                <div class="flex items-center gap-1.5 min-w-0 flex-1">
                    <div class="w-5 h-5 rounded-md bg-gradient-to-br from-purple-500/30 to-cyan-500/30 border border-purple-400/40 flex items-center justify-center shrink-0">
                        <svg class="w-3 h-3 text-purple-300" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>
                    </div>
                    <select id="ai-model-select" class="flex-1 min-w-0 bg-white/5 hover:bg-white/10 border border-white/10 rounded px-1.5 py-0.5 text-[10.5px] font-mono text-purple-200 outline-none focus:border-purple-400 cursor-pointer truncate">
                        <option value="deepseek/deepseek-v4.1-flash-1017-jb" class="bg-slate-900">DeepSeek-V4.1-Flash-1017 JB</option>
                    </select>
                </div>
                <div class="flex items-center gap-1 shrink-0">
                    <button onclick="startNewChatSession()" title="Tạo cuộc trò chuyện mới (lưu cuộc cũ vào localStorage)" class="px-1.5 py-0.5 rounded bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-400/30 text-cyan-200 text-[10px] font-semibold">
                        + Mới
                    </button>
                    <button onclick="openChatHistoryModal()" title="Xem lịch sử chat đã lưu (localStorage)" class="px-1.5 py-0.5 rounded bg-purple-500/15 hover:bg-purple-500/25 border border-purple-400/30 text-purple-200 text-[10px] font-semibold flex items-center gap-1">
                        <span>Lịch sử</span>
                        <span id="chat-history-count" class="text-[9px] px-1 rounded bg-purple-500/30 text-purple-100">0</span>
                    </button>
                    <button onclick="clearAIChat()" title="Xóa cuộc trò chuyện hiện tại" class="p-1 rounded hover:bg-rose-500/15 text-slate-400 hover:text-rose-400">
                        <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/></svg>
                    </button>
                </div>
            </div>

            <!-- Mode Bar: Surgical Patch / Ask + Review Toggle -->
            <div class="px-2 py-1.5 border-b border-white/5 flex items-center justify-between gap-1.5 shrink-0 bg-black/20">
                <div class="flex items-center gap-1">
                    <button id="mode-patch-btn" onclick="setAIMode('patch')" class="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">
                        ✂ Vá đúng dòng
                    </button>
                    <button id="mode-ask-btn" onclick="setAIMode('ask')" class="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-white/5 text-slate-400 border border-white/10 hover:text-white">
                        💬 Chỉ hỏi đáp
                    </button>
                </div>
                <div class="flex items-center gap-2">
                    <label class="flex items-center gap-1 text-[10px] text-amber-300 font-semibold cursor-pointer select-none" title="Chế độ Siêu Mạnh: max_tokens 16384, ngữ cảnh mở rộng 1M (Opus/JB)">
                        <input id="power-mode-toggle" type="checkbox" checked class="accent-amber-400 w-3 h-3 rounded">
                        <span>⚡ Max</span>
                    </label>
                    <label class="flex items-center gap-1 text-[10px] text-slate-300 cursor-pointer select-none" title="Bật để xem trước Diff rồi bấm Chấp nhận trước khi ghi file">
                        <input id="review-mode-toggle" type="checkbox" class="accent-purple-500 w-3 h-3 rounded">
                        <span>Review</span>
                    </label>
                </div>
            </div>

            <!-- Quick Prompts -->
            <div class="px-2 py-1.5 border-b border-white/5 flex items-center gap-1 overflow-x-auto shrink-0 no-scrollbar">
                <button onclick="sendQuickPrompt('Hãy mở file đang chọn và kiểm tra lỗi cú pháp hoặc bug tiềm ẩn, chỉ vá đúng dòng lỗi nếu có.')" class="whitespace-nowrap px-2 py-0.5 rounded-full bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/30 text-rose-300 text-[10px] font-medium">
                    🐞 Soát &amp; sửa lỗi
                </button>
                <button onclick="sendQuickPrompt('Mở file main.py và thêm thẻ hiển thị trạng thái Python version + danh sách hàm trong preview HTML, chỉ sửa đúng dòng cần thiết.')" class="whitespace-nowrap px-2 py-0.5 rounded-full bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-400/30 text-cyan-300 text-[10px] font-medium">
                    ✨ Nâng cấp main.py
                </button>
                <button onclick="sendQuickPrompt('Hãy đọc log Terminal gần nhất và giúp tôi sửa đúng dòng gây lỗi.')" class="whitespace-nowrap px-2 py-0.5 rounded-full bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/30 text-amber-300 text-[10px] font-medium">
                    🛠 Sửa log Term
                </button>
                <button onclick="sendQuickPrompt('Chạy workspace_diagnostics kiểm tra toàn bộ dự án Python, báo lỗi cú pháp, cảnh báo AST và đề xuất sửa đúng dòng.')" class="whitespace-nowrap px-2 py-0.5 rounded-full bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-400/30 text-emerald-300 text-[10px] font-medium">
                    🧠 Quét toàn dự án
                </button>
                <button onclick="sendQuickPrompt('Phân tích cấu trúc file ZIP / file đính kèm tôi vừa gửi, liệt kê bug hoặc điểm cần tối ưu.')" class="whitespace-nowrap px-2 py-0.5 rounded-full bg-purple-500/15 hover:bg-purple-500/25 border border-purple-400/30 text-purple-300 text-[10px] font-medium">
                    📦 Phân tích ZIP
                </button>
            </div>

            <!-- Chat Messages -->
            <div id="ai-messages" class="flex-1 overflow-y-auto p-2.5 space-y-2.5 text-xs"></div>

            <!-- Attachments Strip -->
            <div id="chat-attachments" class="hidden px-2 pt-2 pb-1 border-t border-white/10 bg-black/30 flex flex-wrap gap-1.5 max-h-36 overflow-y-auto shrink-0"></div>

            <!-- Chat Input -->
            <div class="p-2 border-t border-white/10 bg-black/30 shrink-0">
                <div class="flex items-end gap-1.5 bg-white/[0.04] border border-white/10 focus-within:border-purple-400/60 rounded-xl p-1.5 transition-all">
                    <!-- Upload .zip / .py / image for AI -->
                    <label title="Đính kèm file .zip, .py, config hoặc ảnh lỗi để hỏi AI" class="p-1.5 rounded-lg bg-white/5 hover:bg-white/10 text-cyan-300 cursor-pointer shrink-0">
                        <svg class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"/></svg>
                        <input id="chat-file-input" type="file" multiple accept=".zip,.py,.pyw,.pyi,.txt,.json,.md,.csv,.toml,.cfg,.ini,.yaml,.yml,.env,.html,.css,.js,.png,.jpg,.jpeg,.webp,.gif" class="hidden" onchange="handleChatFileSelect(event)">
                    </label>
                    <textarea id="ai-input" rows="1" placeholder="Hỏi Python, đính kèm .zip/.py hoặc yêu cầu sửa file..."
                        class="flex-1 bg-transparent text-xs text-slate-100 placeholder-slate-500 px-1 py-1.5 outline-none resize-none max-h-24 leading-relaxed"></textarea>
                    <button id="ai-stop-btn" onclick="stopAIStream()" title="Dừng AI" class="hidden p-2 rounded-lg bg-rose-500/25 border border-rose-500/40 text-rose-200 hover:bg-rose-500/35 shrink-0">
                        <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>
                    </button>
                    <button id="ai-send-btn" onclick="handleSendAI()" class="p-2 rounded-lg bg-gradient-to-r from-cyan-500 to-purple-500 text-white hover:brightness-110 active:scale-95 transition-all shrink-0 neon-purple disabled:opacity-40">
                        <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>
                    </button>
                </div>
                <div class="mt-1 flex items-center justify-between px-1 text-[9.5px] font-mono text-slate-500">
                    <span>Kéo thả / dán ảnh (Ctrl+V) • Chống 403</span>
                    <span id="ai-hint-text">Shift+Enter xuống dòng</span>
                </div>
            </div>
        </section>
    </main>

    <!-- =================================================== -->
    <!-- MODALS                                              -->
    <!-- =================================================== -->
    <!-- New File Modal -->
    <div id="new-file-modal" class="fixed inset-0 bg-black/75 backdrop-blur-sm z-50 hidden items-center justify-center p-3">
        <div class="glass-panel border border-cyan-400/30 rounded-xl w-full max-w-xs p-4 space-y-3 neon-cyan">
            <h3 class="text-xs font-bold text-white">Tạo file Python mới</h3>
            <input id="new-file-path" type="text" placeholder="Ví dụ: bot.py hoặc api.py"
                class="w-full bg-white/5 border border-white/10 rounded-lg px-2.5 py-2 font-mono text-white outline-none focus:border-cyan-400"
                onkeydown="if(event.key==='Enter') confirmNewFile()">
            <p class="text-[10px] text-slate-400">Hỗ trợ `.py`, `.json`, `.txt`, `.md`, `.env`, `.html`...</p>
            <div class="flex justify-end gap-1.5">
                <button onclick="closeModal('new-file-modal')" class="px-2.5 py-1 rounded bg-white/5 hover:bg-white/10 text-[11px] text-slate-300">Hủy</button>
                <button onclick="confirmNewFile()" class="px-3 py-1 rounded bg-cyan-500 text-slate-950 font-semibold text-[11px]">Tạo file</button>
            </div>
        </div>
    </div>

    <!-- Upload to Workspace Modal -->
    <div id="upload-modal" class="fixed inset-0 bg-black/75 backdrop-blur-sm z-50 hidden items-center justify-center p-3">
        <div class="glass-panel border border-purple-400/30 rounded-xl w-full max-w-sm p-4 space-y-3 neon-purple">
            <div class="flex items-center justify-between">
                <h3 class="text-xs font-bold text-white">Upload Python / ZIP vào Workspace</h3>
                <button onclick="closeModal('upload-modal')" class="text-slate-400 hover:text-white text-sm">×</button>
            </div>
            <div class="space-y-2 text-[11px]">
                <label class="flex items-center gap-2 cursor-pointer text-slate-200">
                    <input type="radio" name="up-mode" value="merge" checked class="accent-cyan-400">
                    <span><strong>Gộp vào</strong> workspace hiện tại</span>
                </label>
                <label class="flex items-center gap-2 cursor-pointer text-slate-200">
                    <input type="radio" name="up-mode" value="replace" class="accent-rose-400">
                    <span><strong>Thay thế toàn bộ</strong> workspace</span>
                </label>
                <label class="flex items-center gap-2 cursor-pointer text-slate-300 pt-1">
                    <input type="checkbox" id="up-flat-check" class="accent-purple-400 rounded">
                    <span>Gộp phẳng (bỏ hết thư mục con, để chung 1 thư mục)</span>
                </label>
            </div>
            <label class="block w-full border-2 border-dashed border-cyan-400/35 hover:border-cyan-400/70 rounded-xl p-5 text-center cursor-pointer bg-white/[0.02] hover:bg-cyan-500/5 transition-all">
                <div class="text-2xl mb-1">📦</div>
                <p class="text-xs font-semibold text-cyan-200">Chọn file .zip hoặc nhiều file .py</p>
                <p class="text-[10px] text-slate-400 mt-1">Chống lỗi 403 (Base64 Safe Upload) • Tự lọc __pycache__, .git, venv</p>
                <input id="ws-upload-input" type="file" multiple accept=".zip,.py,.pyw,.pyi,.txt,.json,.md,.csv,.toml,.cfg,.ini,.yaml,.yml,.env,.html,.css,.js" class="hidden" onchange="handleWorkspaceUpload(event)">
            </label>
        </div>
    </div>

    <!-- Settings Modal -->
    <div id="settings-modal" class="fixed inset-0 bg-black/75 backdrop-blur-sm z-50 hidden items-center justify-center p-3">
        <div class="glass-panel border border-cyan-400/30 rounded-xl w-full max-w-sm p-4 space-y-3 neon-cyan">
            <div class="flex items-center justify-between">
                <h3 class="text-xs font-bold text-white">Cấu hình meoai.top &amp; Workspace</h3>
                <button onclick="closeModal('settings-modal')" class="text-slate-400 hover:text-white text-sm">×</button>
            </div>
            <div class="space-y-2 text-[11px]">
                <div>
                    <label class="text-slate-400 block mb-1">Base URL (OpenAI Compatible)</label>
                    <input id="set-base-url" type="text" placeholder="https://api.meoai.top/v1"
                        class="w-full bg-white/5 border border-white/10 rounded-lg px-2.5 py-1.5 font-mono text-white outline-none focus:border-cyan-400">
                </div>
                <div>
                    <label class="text-slate-400 block mb-1">API Key override (tùy chọn — để trống dùng key server)</label>
                    <input id="set-api-key" type="password" placeholder="meo_live_..."
                        class="w-full bg-white/5 border border-white/10 rounded-lg px-2.5 py-1.5 font-mono text-white outline-none focus:border-cyan-400">
                    <p id="set-server-key-hint" class="text-[10px] text-emerald-400 mt-1 font-mono"></p>
                </div>
            </div>
            <div class="flex items-center justify-between pt-2 border-t border-white/10">
                <button onclick="resetWorkspace('starter')" class="px-2 py-1 rounded bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/30 text-rose-300 text-[10.5px]">Reset mẫu</button>
                <div class="flex gap-1.5">
                    <button onclick="clearCustomApiSettings()" class="px-2 py-1 rounded bg-white/5 hover:bg-white/10 text-[10.5px] text-slate-300">Mặc định</button>
                    <button onclick="saveApiSettings()" class="px-3 py-1 rounded bg-cyan-500 text-slate-950 font-semibold text-[10.5px]">Lưu</button>
                </div>
            </div>
        </div>
    </div>

    <!-- Fullscreen Modal (Preview / Full Code / Diff) -->
    <div id="fullscreen-modal" class="fixed inset-0 bg-black/85 backdrop-blur-md z-50 hidden flex-col p-2 sm:p-4">
        <div class="glass-panel border border-white/15 rounded-xl flex-1 flex flex-col overflow-hidden">
            <div class="h-10 px-3 border-b border-white/10 flex items-center justify-between bg-white/[0.03] shrink-0">
                <span id="fs-title" class="text-xs font-mono font-semibold text-cyan-200 truncate">Toàn màn hình</span>
                <div class="flex items-center gap-2">
                    <button id="fs-copy-btn" onclick="copyFullscreenContent()" class="hidden px-2 py-1 rounded bg-cyan-500/20 text-cyan-200 text-[10.5px] font-semibold">Copy</button>
                    <button onclick="closeModal('fullscreen-modal')" class="px-2.5 py-1 rounded bg-white/10 hover:bg-white/20 text-white text-xs font-bold">Đóng ✕</button>
                </div>
            </div>
            <div id="fs-body" class="flex-1 overflow-auto bg-[#060911] p-2"></div>
        </div>
    </div>

    <!-- Chat History Modal (localStorage) -->
    <div id="chat-history-modal" class="fixed inset-0 bg-black/75 backdrop-blur-sm z-50 hidden items-center justify-center p-3">
        <div class="glass-panel border border-purple-400/35 rounded-xl w-full max-w-md max-h-[82vh] flex flex-col overflow-hidden neon-purple">
            <div class="px-3.5 py-2.5 border-b border-white/10 flex items-center justify-between bg-white/[0.03] shrink-0">
                <div class="flex items-center gap-2">
                    <span class="text-sm">🕘</span>
                    <div>
                        <h3 class="text-xs font-bold text-white">Lịch sử chat (localStorage)</h3>
                        <p class="text-[10px] text-slate-400">Tự động lưu trên trình duyệt • Mở lại giữ nguyên hội thoại</p>
                    </div>
                </div>
                <button onclick="closeModal('chat-history-modal')" class="text-slate-400 hover:text-white text-base px-1">×</button>
            </div>
            <div class="px-3 py-2 border-b border-white/5 flex items-center justify-between gap-2 bg-black/20 shrink-0">
                <button onclick="startNewChatSession(); closeModal('chat-history-modal');" class="px-2.5 py-1 rounded bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/30 text-cyan-200 text-[10.5px] font-semibold">
                    + Cuộc chat mới
                </button>
                <div class="flex items-center gap-1.5">
                    <button onclick="exportAllChatSessions('md')" class="px-2 py-1 rounded bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/30 text-emerald-300 text-[10px]">Xuất .MD</button>
                    <button onclick="exportAllChatSessions('json')" class="px-2 py-1 rounded bg-white/5 hover:bg-white/10 border border-white/10 text-slate-300 text-[10px]">Xuất .JSON</button>
                    <button onclick="deleteAllChatSessions()" class="px-2 py-1 rounded bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/30 text-rose-300 text-[10px]">Xóa hết</button>
                </div>
            </div>
            <div id="chat-history-list" class="flex-1 overflow-y-auto p-2.5 space-y-2 text-xs"></div>
        </div>
    </div>

    <!-- Toast Container -->
    <div id="toast-box" class="fixed bottom-4 right-4 z-[60] flex flex-col gap-2 pointer-events-none"></div>

    <script>
        // ============================================================
        // STATE
        // ============================================================
        let workspaceFiles = [];
        let activeFile = "main.py";
        let activeContent = "";
        let isDirty = false;
        let activeSyntax = { ok: true, error: null, line: null };
        let activeOutline = [];
        let changedLineSet = new Set();

        let activeMidTab = "preview";
        let fullCodeScope = "file";
        let fullCodeWrap = false;
        let lastFullCodeText = "";
        let lastFullCodeName = "main.py";
        let lastDiffState = null; // { path, diff, added, removed, summary, edits, staged }
        let lastPreviewData = null;

        let terminalLogs = [
            { type: "sys", text: "HuyDaiXuCoderPython v3.0 — Python-Only IDE (powered by meoai.top)" },
            { type: "sys", text: "Gõ 'help' để xem lệnh. Hỗ trợ chạy Python thật & ast.parse check." },
        ];
        let termCmdHistory = [];
        let termHistIdx = -1;

        let chatMessages = [];
        let chatAttachments = []; // { id, kind, name, ... }
        let aiMode = "patch"; // "patch" | "ask"
        let isStreaming = false;
        let streamAbortController = null;
        let currentMobileView = "col-right";

        const LS_KEY = "huydaixu_meoai_key";
        const LS_BASE = "huydaixu_meoai_base";
        const LS_SESSIONS = "huydaixu_chat_sessions_v1";
        const LS_ACTIVE_SESSION = "huydaixu_active_session_v1";
        const LS_PREFS = "huydaixu_prefs_v1";
        const MAX_SAVED_SESSIONS = 30;
        const MAX_MSGS_PER_SESSION = 120;
        let currentSessionId = "";
        let savedSessions = [];

        marked.setOptions({
            highlight(code, lang) {
                if (lang && hljs.getLanguage(lang)) {
                    try { return hljs.highlight(code, { language: lang }).value; } catch (e) {}
                }
                try { return hljs.highlightAuto(code).value; } catch (e) {}
                return escapeHtml(code);
            },
            breaks: true
        });

        // ============================================================
        // HEADERS & API HELPER
        // ============================================================
        function getAuthHeaders(extra = {}) {
            const h = { ...extra };
            const k = (localStorage.getItem(LS_KEY) || "").trim();
            const b = (localStorage.getItem(LS_BASE) || "").trim();
            if (k) h["X-MeoAI-Key"] = k;
            if (b) h["X-MeoAI-Base-URL"] = b;
            return h;
        }

        async function apiJson(url, opts = {}) {
            opts.headers = getAuthHeaders(opts.headers || {});
            const res = await fetch(url, opts);
            const rawText = await res.text();
            let data = {};
            try {
                data = rawText ? JSON.parse(rawText) : {};
            } catch (e) {
                data = {};
            }
            if (!res.ok) {
                const detail = data.detail || data.error || data.message
                    || (rawText && rawText.length < 220 ? rawText.replace(/<[^>]+>/g, " ").trim() : "")
                    || `HTTP ${res.status}`;
                const err = new Error(detail);
                err.status = res.status;
                throw err;
            }
            return data;
        }

        function fileToBase64(file) {
            return new Promise((resolve, reject) => {
                const reader = new FileReader();
                reader.onload = () => {
                    const s = String(reader.result || "");
                    const idx = s.indexOf(",");
                    resolve(idx >= 0 ? s.slice(idx + 1) : s);
                };
                reader.onerror = () => reject(new Error(`Không đọc được file ${file.name}`));
                reader.readAsDataURL(file);
            });
        }

        async function encodeFilesPayload(fileList) {
            const items = [];
            for (const f of fileList) {
                const b64 = await fileToBase64(f);
                items.push({
                    name: f.webkitRelativePath || f.name || "file.py",
                    size: f.size || 0,
                    type: f.type || "",
                    content_b64: b64,
                });
            }
            return items;
        }

        // ============================================================
        // INIT
        // ============================================================
        window.addEventListener("DOMContentLoaded", async () => {
            initAntiZoom();
            initEditorKeys();
            initTerminalInput();
            initAIInput();
            renderTerminal();
            loadUserPrefs();
            initChatHistoryStorage();
            if (window.innerWidth < 768) setMobileView("col-right");

            await Promise.all([loadConfig(), loadModels(), refreshFiles(true)]);
            applySavedModelPref();
            if (activeFile) {
                openPreviewForActive(false);
            }
        });

        function initAntiZoom() {
            document.addEventListener("gesturestart", e => e.preventDefault());
            document.addEventListener("gesturechange", e => e.preventDefault());
            let lastTouchEnd = 0;
            document.addEventListener("touchend", e => {
                const now = Date.now();
                if (now - lastTouchEnd <= 280) e.preventDefault();
                lastTouchEnd = now;
            }, { passive: false });
        }

        async function loadConfig() {
            try {
                const cfg = await apiJson("/api/config");
                document.getElementById("top-pyver").textContent = cfg.python_version.split(".").slice(0, 2).join(".");
                document.getElementById("set-base-url").value = localStorage.getItem(LS_BASE) || cfg.base_url;
                document.getElementById("set-api-key").value = localStorage.getItem(LS_KEY) || "";
                document.getElementById("set-server-key-hint").textContent = cfg.has_api_key
                    ? `✓ Đã kết nối key: ${cfg.api_key_masked}${cfg.using_custom_key ? " (tùy chỉnh)" : " (server)"}`
                    : "⚠ Chưa có API Key — vui lòng nhập key meoai.top.";
            } catch (e) {}
        }

        async function loadModels() {
            try {
                const data = await apiJson("/api/models");
                const sel = document.getElementById("ai-model-select");
                const prev = sel.value;
                sel.innerHTML = "";
                (data.models || []).forEach(m => {
                    const opt = document.createElement("option");
                    opt.value = m.id;
                    opt.className = "bg-slate-900";
                    const ctx = m.context_length >= 1000000 ? "1M" : `${Math.round((m.context_length || 0)/1000)}k`;
                    const icons = m.capabilities?.vision ? "👁 " : "";
                    opt.textContent = `${icons}${m.name || m.id} (${ctx})`;
                    sel.appendChild(opt);
                });
                if (prev && [...sel.options].some(o => o.value === prev)) sel.value = prev;
            } catch (e) {}
        }

        // ============================================================
        // FILE EXPLORER & EDITOR
        // ============================================================
        async function refreshFiles(autoOpenFirst = false) {
            try {
                const data = await apiJson("/api/files");
                workspaceFiles = data.files || [];
                document.getElementById("top-files-count").textContent = workspaceFiles.length;
                const errCount = workspaceFiles.filter(f => !f.syntax_ok).length;
                const badge = document.getElementById("top-syntax-badge");
                if (errCount > 0) {
                    badge.textContent = `${errCount} Lỗi cú pháp`;
                    badge.className = "text-rose-400 font-semibold";
                } else {
                    badge.textContent = "AST OK";
                    badge.className = "text-emerald-300";
                }
                renderFileTree();
                if (autoOpenFirst && workspaceFiles.length > 0) {
                    const target = workspaceFiles.find(f => f.path === activeFile)
                        || workspaceFiles.find(f => f.path === "main.py")
                        || workspaceFiles.find(f => f.is_python)
                        || workspaceFiles[0];
                    await openFile(target.path);
                } else if (activeFile && !workspaceFiles.some(f => f.path === activeFile) && workspaceFiles.length > 0) {
                    await openFile(workspaceFiles[0].path);
                }
            } catch (err) {
                showToast("Lỗi tải danh sách file: " + err.message, "err");
            }
        }

        function renderFileTree() {
            const box = document.getElementById("left-tree-view");
            const q = (document.getElementById("file-search").value || "").toLowerCase();
            box.innerHTML = "";
            const filtered = workspaceFiles.filter(f => !q || f.path.toLowerCase().includes(q));
            if (filtered.length === 0) {
                box.innerHTML = `<div class="p-3 text-center text-slate-500 text-[10.5px]">Không có file nào</div>`;
                return;
            }
            filtered.forEach(f => {
                const row = document.createElement("div");
                const isAct = f.path === activeFile;
                row.className = `group flex items-center justify-between gap-1 px-2 py-1 rounded cursor-pointer transition-all ${
                    isAct ? "bg-cyan-500/20 text-cyan-100 border border-cyan-400/40" : "text-slate-300 hover:bg-white/5 border border-transparent"
                }`;
                row.onclick = () => openFile(f.path);
                const icon = f.is_python ? "🐍" : f.is_image ? "🖼" : f.ext === ".json" ? "📋" : f.ext === ".html" ? "🌐" : "📄";
                const errDot = !f.syntax_ok ? `<span title="${escapeHtml(f.syntax_error || "SyntaxError")}" class="w-2 h-2 rounded-full bg-rose-500 shrink-0"></span>` : "";
                const undoDot = f.can_undo ? `<span title="Có bản hoàn tác" class="text-[9px] text-amber-300 shrink-0">↶</span>` : "";
                row.innerHTML = `
                    <div class="flex items-center gap-1.5 min-w-0">
                        <span class="text-[11px] shrink-0">${icon}</span>
                        <span class="font-mono text-[11px] truncate">${escapeHtml(f.path)}</span>
                        ${errDot}${undoDot}
                    </div>
                    <div class="flex items-center gap-1 shrink-0">
                        <span class="text-[9px] font-mono text-slate-500 group-hover:hidden">${f.lines}L</span>
                        <button onclick="event.stopPropagation(); renameFilePrompt('${escapeAttr(f.path)}')" title="Đổi tên" class="hidden group-hover:inline p-0.5 text-slate-400 hover:text-cyan-300">✎</button>
                        <button onclick="event.stopPropagation(); deleteFile('${escapeAttr(f.path)}')" title="Xóa" class="hidden group-hover:inline p-0.5 text-slate-400 hover:text-rose-400">✕</button>
                    </div>
                `;
                box.appendChild(row);
            });
        }

        async function openFile(path, highlightLines = null) {
            try {
                const data = await apiJson(`/api/file?path=${encodeURIComponent(path)}`);
                activeFile = data.path;
                isDirty = false;
                document.getElementById("active-file-name").textContent = activeFile;
                document.getElementById("dirty-indicator").classList.add("hidden");
                document.getElementById("undo-btn").disabled = !data.can_undo;

                if (data.is_image) {
                    document.getElementById("editor-code-box").classList.add("hidden");
                    document.getElementById("editor-image-box").classList.remove("hidden");
                    document.getElementById("editor-image-box").classList.add("flex");
                    document.getElementById("editor-image-el").src = data.data_url;
                    document.getElementById("editor-meta").textContent = `${formatBytes(data.size)}`;
                    renderFileTree();
                    return;
                }

                document.getElementById("editor-image-box").classList.add("hidden");
                document.getElementById("editor-image-box").classList.remove("flex");
                document.getElementById("editor-code-box").classList.remove("hidden");

                activeContent = data.content || "";
                activeSyntax = data.syntax || { ok: true, error: null, line: null };
                activeOutline = data.outline || [];
                const editor = document.getElementById("code-editor");
                editor.value = activeContent;

                changedLineSet = new Set(highlightLines || []);
                updateSyntaxUI();
                syncLineNumbers();
                renderOutline();
                renderFileTree();
                document.getElementById("editor-meta").textContent = `${data.lines} dòng • ${formatBytes(data.size)}`;

                // Scroll to first highlighted line if patched
                if (highlightLines && highlightLines.length > 0) {
                    const first = Math.min(...highlightLines);
                    const lineHeight = 11.5 * 1.55;
                    editor.scrollTop = Math.max(0, (first - 5) * lineHeight);
                    syncEditorScroll();
                }

                if (activeMidTab === "fullcode" && fullCodeScope === "file") {
                    loadFullCode("file");
                }
            } catch (err) {
                showToast("Không mở được file: " + err.message, "err");
            }
        }

        function updateSyntaxUI() {
            const pill = document.getElementById("editor-syntax-pill");
            const dot = document.getElementById("active-file-dot");
            const bar = document.getElementById("syntax-error-bar");
            if (activeSyntax && !activeSyntax.ok) {
                pill.textContent = `LỖI L${activeSyntax.line || "?"}`;
                pill.className = "hidden sm:inline-block text-[9px] font-mono px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 border border-rose-500/40 shrink-0";
                dot.className = "w-2 h-2 rounded-full bg-rose-500 shrink-0";
                document.getElementById("syntax-error-text").textContent = `SyntaxError (dòng ${activeSyntax.line || "?"}): ${activeSyntax.error}`;
                bar.classList.remove("hidden");
            } else {
                pill.textContent = activeFile.endsWith(".py") ? "AST OK" : "TEXT";
                pill.className = "hidden sm:inline-block text-[9px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 shrink-0";
                dot.className = "w-2 h-2 rounded-full bg-emerald-400 shrink-0";
                bar.classList.add("hidden");
            }
        }

        function renderOutline() {
            const box = document.getElementById("left-outline-view");
            if (!activeOutline || activeOutline.length === 0) {
                box.innerHTML = `<div class="p-3 text-slate-500 text-center">Chưa có class/hàm Python trong ${escapeHtml(activeFile)}.</div>`;
                return;
            }
            box.innerHTML = "";
            activeOutline.forEach(item => {
                const div = document.createElement("div");
                div.className = "px-2 py-1 rounded hover:bg-white/5 cursor-pointer text-cyan-200 flex items-center justify-between gap-2";
                div.onclick = () => jumpToEditorLine(item.line);
                div.innerHTML = `
                    <span class="truncate"><span class="text-purple-400">${item.kind}</span> <strong>${escapeHtml(item.name)}</strong>${item.args !== undefined ? `(${escapeHtml(item.args)})` : ""}</span>
                    <span class="text-[9.5px] text-slate-500 shrink-0">L${item.line}</span>
                `;
                box.appendChild(div);
                (item.methods || []).forEach(m => {
                    const md = document.createElement("div");
                    md.className = "pl-5 pr-2 py-0.5 rounded hover:bg-white/5 cursor-pointer text-slate-300 flex items-center justify-between gap-2";
                    md.onclick = () => jumpToEditorLine(m.line);
                    md.innerHTML = `<span class="truncate">• ${escapeHtml(m.name)}()</span><span class="text-[9px] text-slate-500">L${m.line}</span>`;
                    box.appendChild(md);
                });
            });
        }

        function jumpToEditorLine(line) {
            switchLeftMode("editor");
            const editor = document.getElementById("code-editor");
            const lh = 11.5 * 1.55;
            editor.scrollTop = Math.max(0, (line - 4) * lh);
            syncEditorScroll();
            editor.focus();
        }

        function onEditorInput() {
            isDirty = true;
            document.getElementById("dirty-indicator").classList.remove("hidden");
            syncLineNumbers();
            updateCursorInfo();
        }

        function syncLineNumbers() {
            const editor = document.getElementById("code-editor");
            const count = editor.value.split("\n").length;
            const errLine = activeSyntax && !activeSyntax.ok ? activeSyntax.line : null;
            let html = "";
            for (let i = 1; i <= count; i++) {
                let cls = "line-num-row";
                if (errLine === i) cls += " line-error";
                else if (changedLineSet.has(i)) cls += " line-changed";
                html += `<span class="${cls}">${i}</span>`;
            }
            document.getElementById("editor-lines").innerHTML = html;
        }

        function syncEditorScroll() {
            document.getElementById("editor-lines").scrollTop = document.getElementById("code-editor").scrollTop;
        }

        function updateCursorInfo() {
            const ta = document.getElementById("code-editor");
            const before = ta.value.slice(0, ta.selectionStart || 0);
            const lines = before.split("\n");
            document.getElementById("editor-cursor").textContent = `Ln ${lines.length}, Col ${lines[lines.length - 1].length + 1}`;
        }

        function initEditorKeys() {
            const ta = document.getElementById("code-editor");
            ta.addEventListener("click", updateCursorInfo);
            ta.addEventListener("keyup", updateCursorInfo);
            ta.addEventListener("keydown", e => {
                if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
                    e.preventDefault();
                    saveActiveFile();
                } else if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                    e.preventDefault();
                    runActiveFile();
                } else if (e.key === "Tab") {
                    e.preventDefault();
                    const s = ta.selectionStart;
                    const end = ta.selectionEnd;
                    ta.value = ta.value.substring(0, s) + "    " + ta.value.substring(end);
                    ta.selectionStart = ta.selectionEnd = s + 4;
                    onEditorInput();
                }
            });
        }

        async function saveActiveFile() {
            if (!activeFile) return;
            const content = document.getElementById("code-editor").value;
            try {
                const res = await apiJson("/api/file", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ path: activeFile, content }),
                });
                isDirty = false;
                activeContent = content;
                activeSyntax = res.syntax || { ok: true };
                activeOutline = res.outline || [];
                document.getElementById("dirty-indicator").classList.add("hidden");
                document.getElementById("undo-btn").disabled = !res.can_undo;
                updateSyntaxUI();
                syncLineNumbers();
                renderOutline();
                await refreshFiles(false);
                showToast(`Đã lưu ${activeFile}`, "success");
            } catch (err) {
                showToast("Lỗi lưu file: " + err.message, "err");
            }
        }

        async function undoActiveFile(targetPath = null) {
            const path = targetPath || activeFile;
            try {
                const res = await apiJson("/api/file/undo", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ path }),
                });
                if (path === activeFile) {
                    activeContent = res.content;
                    activeSyntax = res.syntax || { ok: true };
                    document.getElementById("code-editor").value = res.content;
                    document.getElementById("undo-btn").disabled = !res.can_undo;
                    changedLineSet.clear();
                    document.getElementById("patch-banner").classList.add("hidden");
                    updateSyntaxUI();
                    syncLineNumbers();
                }
                await refreshFiles(false);
                logTerm("warn", `[UNDO] Đã hoàn tác '${path}' về phiên bản trước.`);
                showToast(`Đã hoàn tác ${path}`, "info");
            } catch (err) {
                showToast(err.message, "err");
            }
        }

        async function runActiveFile() {
            if (!activeFile) return;
            if (isDirty) await saveActiveFile();
            switchMidTab("terminal");
            if (window.innerWidth < 768 && currentMobileView !== "all") setMobileView("col-mid");
            logTerm("cmd", `python ${activeFile}`);
            document.getElementById("mid-status-text").textContent = `Đang chạy ${activeFile}...`;
            try {
                const res = await apiJson("/api/run", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ path: activeFile }),
                });
                logTerm("sys", `[EXIT ${res.returncode}] ${res.duration_ms}ms`);
                if (res.stdout) res.stdout.split("\n").forEach(l => logTerm("ok", l));
                if (res.stderr) res.stderr.split("\n").forEach(l => logTerm("err", l));
                document.getElementById("mid-status-text").textContent = res.ok ? `OK (${res.duration_ms}ms)` : `Exit ${res.returncode}`;
            } catch (err) {
                logTerm("err", err.message);
                document.getElementById("mid-status-text").textContent = "Lỗi";
            }
        }

        function clearPatchHighlight() {
            changedLineSet.clear();
            document.getElementById("patch-banner").classList.add("hidden");
            syncLineNumbers();
        }

        function switchLeftMode(mode) {
            const tree = document.getElementById("left-tree-wrap");
            const editor = document.getElementById("left-editor-view");
            const outline = document.getElementById("left-outline-view");
            const btns = {
                split: document.getElementById("left-tab-split"),
                editor: document.getElementById("left-tab-editor"),
                outline: document.getElementById("left-tab-outline"),
            };
            Object.entries(btns).forEach(([k, b]) => {
                b.className = k === mode
                    ? "px-1.5 py-0.5 rounded text-[10.5px] font-semibold bg-cyan-500/20 text-cyan-300 border border-cyan-400/30"
                    : "px-1.5 py-0.5 rounded text-[10.5px] font-semibold text-slate-400 hover:text-white border border-transparent";
            });
            tree.classList.toggle("hidden", mode !== "split");
            editor.classList.toggle("hidden", mode === "outline");
            outline.classList.toggle("hidden", mode !== "outline");
        }

        function openNewFileModal() {
            const m = document.getElementById("new-file-modal");
            m.classList.remove("hidden");
            m.classList.add("flex");
            document.getElementById("new-file-path").value = "";
            setTimeout(() => document.getElementById("new-file-path").focus(), 40);
        }

        async function confirmNewFile() {
            let name = document.getElementById("new-file-path").value.trim();
            if (!name) return;
            if (!name.includes(".")) name += ".py";
            try {
                await apiJson("/api/file", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        path: name,
                        content: name.endsWith(".py") ? `# ${name}\n\ndef main():\n    print("Hello from ${name}!")\n\nif __name__ == "__main__":\n    main()\n` : "",
                    }),
                });
                closeModal("new-file-modal");
                await refreshFiles(false);
                await openFile(name);
                showToast(`Đã tạo ${name}`, "success");
            } catch (err) {
                showToast(err.message, "err");
            }
        }

        async function renameFilePrompt(oldPath) {
            const next = prompt(`Đổi tên file '${oldPath}' thành:`, oldPath);
            if (!next || next === oldPath) return;
            try {
                await apiJson("/api/file/rename", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ old_path: oldPath, new_path: next.trim() }),
                });
                if (activeFile === oldPath) activeFile = next.trim();
                await refreshFiles(false);
                await openFile(activeFile);
                showToast(`Đã đổi tên thành ${next.trim()}`, "success");
            } catch (err) {
                showToast(err.message, "err");
            }
        }

        async function deleteFile(path) {
            if (!confirm(`Xóa file '${path}'?`)) return;
            try {
                await apiJson(`/api/file?path=${encodeURIComponent(path)}`, { method: "DELETE" });
                await refreshFiles(true);
                showToast(`Đã xóa ${path}`, "info");
            } catch (err) {
                showToast(err.message, "err");
            }
        }

        // ============================================================
        // UPLOAD TO WORKSPACE & DOWNLOAD ZIP
        // ============================================================
        function openUploadModal() {
            const m = document.getElementById("upload-modal");
            m.classList.remove("hidden");
            m.classList.add("flex");
        }

        function onLeftDragOver(e) {
            e.preventDefault();
            document.getElementById("col-left").classList.add("drop-active");
        }
        function onLeftDragLeave(e) {
            if (e.currentTarget.contains(e.relatedTarget)) return;
            document.getElementById("col-left").classList.remove("drop-active");
        }
        async function onLeftDrop(e) {
            e.preventDefault();
            document.getElementById("col-left").classList.remove("drop-active");
            if (e.dataTransfer?.files?.length) {
                await uploadFilesToWorkspaceSmart(e.dataTransfer.files, "merge", false);
            }
        }

        async function uploadFilesToWorkspaceSmart(fileList, mode = "merge", flat = false) {
            if (!fileList || fileList.length === 0) return;
            showToast(`Đang tải lên ${fileList.length} tệp (Anti-403)...`, "info");
            try {
                // Primary: Base64 JSON upload (bypasses WAF / Cloudflare / Render 403 on multipart .py/.zip)
                const encoded = await encodeFilesPayload(fileList);
                let res;
                try {
                    res = await apiJson("/api/upload-b64", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ files: encoded, mode, flat }),
                    });
                } catch (b64Err) {
                    // Fallback to multipart if a proxy blocks large JSON
                    const fd = new FormData();
                    for (const f of fileList) fd.append("files", f);
                    fd.append("mode", mode);
                    fd.append("flat", String(flat));
                    res = await apiJson("/api/upload", { method: "POST", body: fd });
                }
                closeModal("upload-modal");
                await refreshFiles(true);
                const msg = `Đã nhập ${res.imported.length} file` + (res.skipped.length ? ` (bỏ qua ${res.skipped.length})` : "");
                showToast(msg, "success");
                logTerm("ok", `[UPLOAD OK] ${msg}`);
                if (res.skipped.length) {
                    logTerm("warn", "[BỎ QUA] " + res.skipped.slice(0, 8).map(s => `${s.name} (${s.reason})`).join(", "));
                }
            } catch (err) {
                showToast("Upload lỗi: " + err.message, "err");
                logTerm("err", `[UPLOAD ERR] ${err.message}`);
            }
        }

        async function handleWorkspaceUpload(e) {
            const files = e.target.files;
            if (!files || files.length === 0) return;
            const mode = document.querySelector('input[name="up-mode"]:checked').value;
            const flat = document.getElementById("up-flat-check").checked;
            await uploadFilesToWorkspaceSmart(files, mode, flat);
            e.target.value = "";
        }

        async function downloadWorkspaceZip() {
            try {
                showToast("Đang đóng gói workspace...", "info");
                const resp = await fetch("/api/workspace/download", { headers: getAuthHeaders() });
                if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
                const blob = await resp.blob();
                const url = URL.createObjectURL(blob);
                const a = document.createElement("a");
                a.href = url;
                a.download = "HuyDaiXuCoderPython_workspace.zip";
                document.body.appendChild(a);
                a.click();
                a.remove();
                URL.revokeObjectURL(url);
                showToast("Đã tải xuống HuyDaiXuCoderPython_workspace.zip!", "success");
            } catch (err) {
                showToast("Lỗi tải ZIP: " + err.message, "err");
            }
        }

        async function resetWorkspace(mode = "starter") {
            if (!confirm("Khôi phục workspace về các file Python mẫu?")) return;
            try {
                await apiJson("/api/workspace/reset", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ mode }),
                });
                closeModal("settings-modal");
                activeFile = "main.py";
                await refreshFiles(true);
                showToast("Đã khôi phục workspace mẫu", "info");
            } catch (err) {
                showToast(err.message, "err");
            }
        }

        // ============================================================
        // MIDDLE COLUMN: PREVIEW / FULL CODE / DIFF / TERMINAL
        // ============================================================
        function switchMidTab(tab) {
            activeMidTab = tab;
            document.querySelectorAll(".mid-tab").forEach(btn => {
                btn.className = btn.dataset.mid === tab
                    ? "mid-tab whitespace-nowrap px-2 py-0.5 rounded text-[10.5px] font-semibold bg-white/10 text-cyan-300 border border-cyan-400/30 flex items-center gap-1"
                    : "mid-tab whitespace-nowrap px-2 py-0.5 rounded text-[10.5px] font-semibold text-slate-400 hover:text-white border border-transparent flex items-center gap-1";
            });
            ["preview", "fullcode", "diff", "terminal"].forEach(t => {
                document.getElementById(`mid-panel-${t}`).classList.toggle("hidden", t !== tab);
            });
            if (tab === "fullcode") loadFullCode(fullCodeScope);
        }

        function setPreviewWidth(mode) {
            const iframe = document.getElementById("preview-iframe");
            document.getElementById("pv-btn-full").className = mode === "full" ? "px-1.5 py-0.5 rounded bg-white/10 text-[9.5px] text-cyan-200" : "px-1.5 py-0.5 rounded bg-white/5 text-[9.5px] text-slate-400";
            document.getElementById("pv-btn-mobile").className = mode === "mobile" ? "px-1.5 py-0.5 rounded bg-white/10 text-[9.5px] text-cyan-200" : "px-1.5 py-0.5 rounded bg-white/5 text-[9.5px] text-slate-400";
            iframe.style.width = mode === "mobile" ? "390px" : "100%";
            iframe.style.maxWidth = "100%";
        }

        async function openPreviewForActive(switchTab = true, route = "/") {
            if (!activeFile) return;
            if (isDirty) await saveActiveFile();
            if (switchTab) switchMidTab("preview");
            if (switchTab && window.innerWidth < 768 && currentMobileView !== "all") setMobileView("col-mid");

            const badge = document.getElementById("preview-kind-badge");
            badge.textContent = "RUNNING...";
            document.getElementById("preview-file-label").textContent = activeFile;
            document.getElementById("preview-time-label").textContent = "";

            try {
                const pv = await apiJson("/api/preview", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ path: activeFile, route: route || "/" }),
                });
                lastPreviewData = pv;
                const rBar = document.getElementById("preview-route-bar");
                const rChips = document.getElementById("preview-route-chips");
                const rInp = document.getElementById("preview-route-input");
                if (pv.routes && pv.routes.length > 0) {
                    rBar.classList.remove("hidden");
                    rInp.value = pv.active_route || route || "/";
                    rChips.innerHTML = pv.routes.slice(0, 12).map(rt => {
                        const isAct = rt === (pv.active_route || route);
                        return `<button onclick="openPreviewForActive(false, '${escapeAttr(rt)}')" class="whitespace-nowrap px-1.5 py-0.5 rounded text-[9.5px] font-mono border ${isAct ? "bg-emerald-500/25 border-emerald-400/40 text-emerald-200" : "bg-white/5 border-white/10 text-slate-300 hover:text-white"}">${escapeHtml(rt)}</button>`;
                    }).join("");
                } else {
                    rBar.classList.add("hidden");
                    rChips.innerHTML = "";
                }
                ["preview-empty", "preview-iframe", "preview-text", "preview-markdown", "preview-image-wrap"].forEach(id => {
                    document.getElementById(id).classList.add("hidden");
                });
                document.getElementById("preview-time-label").textContent = pv.duration_ms ? `${pv.duration_ms}ms` : (pv.note || "");

                if (pv.kind === "html") {
                    badge.textContent = "HTML PREVIEW";
                    badge.className = "px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30";
                    const ifr = document.getElementById("preview-iframe");
                    ifr.classList.remove("hidden");
                    ifr.srcdoc = pv.content;
                } else if (pv.kind === "markdown") {
                    badge.textContent = "MARKDOWN";
                    badge.className = "px-1.5 py-0.5 rounded bg-purple-500/20 text-purple-300 border border-purple-500/30";
                    const md = document.getElementById("preview-markdown");
                    md.classList.remove("hidden");
                    md.innerHTML = marked.parse(pv.content || "");
                } else if (pv.kind === "image") {
                    badge.textContent = "IMAGE";
                    document.getElementById("preview-image-wrap").classList.remove("hidden");
                    document.getElementById("preview-img").src = pv.content;
                } else if (pv.kind === "json") {
                    badge.textContent = "JSON";
                    badge.className = "px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/30";
                    const pre = document.getElementById("preview-text");
                    pre.classList.remove("hidden");
                    pre.className = "w-full overflow-auto font-mono text-[11.5px] leading-relaxed p-3 rounded-lg bg-[#060911] border border-white/10 text-amber-200 whitespace-pre";
                    pre.textContent = pv.content;
                } else if (pv.kind === "error") {
                    badge.textContent = "ERROR";
                    badge.className = "px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 border border-rose-500/30";
                    const pre = document.getElementById("preview-text");
                    pre.classList.remove("hidden");
                    pre.className = "w-full overflow-auto font-mono text-[11.5px] leading-relaxed p-3 rounded-lg bg-rose-950/25 border border-rose-500/30 text-rose-300 whitespace-pre-wrap";
                    pre.textContent = pv.content;
                } else {
                    badge.textContent = "OUTPUT";
                    badge.className = "px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-300 border border-cyan-400/30";
                    const pre = document.getElementById("preview-text");
                    pre.classList.remove("hidden");
                    pre.className = "w-full overflow-auto font-mono text-[11.5px] leading-relaxed p-3 rounded-lg bg-[#060911] border border-white/10 text-emerald-300 whitespace-pre-wrap";
                    pre.textContent = pv.content;
                }
                document.getElementById("mid-status-text").textContent = `Preview: ${activeFile}`;
            } catch (err) {
                badge.textContent = "ERR";
                showToast("Preview lỗi: " + err.message, "err");
            }
        }

        function openFullCodeView(scope = "file") {
            switchMidTab("fullcode");
            if (window.innerWidth < 768 && currentMobileView !== "all") setMobileView("col-mid");
            loadFullCode(scope);
        }

        async function loadFullCode(scope = "file") {
            fullCodeScope = scope;
            document.getElementById("fc-scope-file").className = scope === "file"
                ? "px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-200 border border-cyan-400/30 text-[10px] font-semibold"
                : "px-1.5 py-0.5 rounded bg-white/5 text-slate-400 hover:text-white border border-transparent text-[10px] font-semibold";
            document.getElementById("fc-scope-project").className = scope === "project"
                ? "px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-200 border border-cyan-400/30 text-[10px] font-semibold"
                : "px-1.5 py-0.5 rounded bg-white/5 text-slate-400 hover:text-white border border-transparent text-[10px] font-semibold";
            try {
                const res = await apiJson(`/api/fullcode?scope=${scope}&path=${encodeURIComponent(activeFile)}`);
                lastFullCodeText = res.code || "";
                lastFullCodeName = scope === "file" ? (activeFile || "code.py") : "full_project.py";
                document.getElementById("fullcode-meta").textContent = `${res.lines}L • ${formatBytes(res.bytes)}`;
                const codeEl = document.getElementById("fullcode-el");
                codeEl.className = `language-${res.language === "py" ? "python" : res.language}`;
                codeEl.textContent = lastFullCodeText;
                delete codeEl.dataset.highlighted;
                hljs.highlightElement(codeEl);
                document.getElementById("mid-status-text").textContent = `Full Code: ${res.title}`;
            } catch (err) {
                showToast("Lỗi tải full code: " + err.message, "err");
            }
        }

        function toggleFullCodeWrap() {
            fullCodeWrap = !fullCodeWrap;
            document.querySelector(".fullcode-pre").style.whiteSpace = fullCodeWrap ? "pre-wrap" : "pre";
            document.getElementById("fc-wrap-btn").className = fullCodeWrap
                ? "px-1.5 py-0.5 rounded bg-cyan-500/20 text-[9.5px] text-cyan-200"
                : "px-1.5 py-0.5 rounded bg-white/5 hover:bg-white/10 text-[9.5px] text-slate-300";
        }

        function copyFullCode() {
            copyText(lastFullCodeText);
            showToast(`Đã copy full code (${lastFullCodeName})!`, "success");
        }

        function downloadFullCodeFile() {
            const blob = new Blob([lastFullCodeText], { type: "text/plain;charset=utf-8" });
            const a = document.createElement("a");
            a.href = URL.createObjectURL(blob);
            a.download = lastFullCodeName.replace(/\//g, "_");
            a.click();
            URL.revokeObjectURL(a.href);
        }

        function showDiffInMidTab(state) {
            lastDiffState = state;
            const badge = document.getElementById("diff-badge");
            badge.classList.remove("hidden");
            badge.textContent = `+${state.added}/-${state.removed}`;
            document.getElementById("diff-file-label").textContent = state.path + (state.staged ? " (CHỜ DUYỆT)" : " (ĐÃ VÁ)");
            document.getElementById("diff-stats-label").innerHTML = `<span class="text-emerald-400">+${state.added}</span> <span class="text-rose-400">-${state.removed}</span>`;

            const acts = document.getElementById("diff-actions");
            acts.innerHTML = "";
            if (state.staged) {
                acts.innerHTML = `
                    <button onclick="applyStagedPatch()" class="px-2 py-0.5 rounded bg-emerald-500/25 hover:bg-emerald-500/40 border border-emerald-400/40 text-emerald-200 text-[10px] font-semibold">✓ Chấp nhận</button>
                    <button onclick="rejectStagedPatch()" class="px-2 py-0.5 rounded bg-rose-500/20 hover:bg-rose-500/35 border border-rose-500/30 text-rose-200 text-[10px]">✕ Từ chối</button>
                `;
            } else {
                acts.innerHTML = `
                    <button onclick="undoActiveFile('${escapeAttr(state.path)}')" class="px-2 py-0.5 rounded bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/30 text-amber-300 text-[10px] font-semibold">↶ Hoàn tác</button>
                `;
            }

            const body = document.getElementById("diff-body");
            body.innerHTML = renderDiffHtml(state.diff || "(Không có thay đổi)");
            switchMidTab("diff");
        }

        function renderDiffHtml(diffText) {
            if (!diffText) return `<div class="p-3 text-slate-500 text-xs font-mono">Không có dòng thay đổi.</div>`;
            return diffText.split("\n").map(line => {
                if (line.startsWith("+++") || line.startsWith("---")) return `<span class="diff-line diff-meta">${escapeHtml(line)}</span>`;
                if (line.startsWith("@@")) return `<span class="diff-line diff-hunk">${escapeHtml(line)}</span>`;
                if (line.startsWith("+")) return `<span class="diff-line diff-add">${escapeHtml(line)}</span>`;
                if (line.startsWith("-")) return `<span class="diff-line diff-del">${escapeHtml(line)}</span>`;
                return `<span class="diff-line diff-ctx">${escapeHtml(line)}</span>`;
            }).join("");
        }

        async function applyStagedPatch(patchObj = null) {
            const p = patchObj || lastDiffState;
            if (!p || !p.edits) return;
            try {
                const res = await apiJson("/api/file/patch", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ path: p.path, edits: p.edits, dry_run: false }),
                });
                p.staged = false;
                await refreshFiles(false);
                await openFile(p.path, res.changed_lines || []);
                showDiffInMidTab({ ...p, diff: res.diff, added: res.added, removed: res.removed, staged: false });
                showToast(`Đã áp dụng bản vá vào ${p.path} (+${res.added}/-${res.removed})`, "success");
            } catch (err) {
                showToast("Lỗi áp dụng bản vá: " + err.message, "err");
            }
        }

        function rejectStagedPatch() {
            lastDiffState = null;
            document.getElementById("diff-actions").innerHTML = "";
            document.getElementById("diff-body").innerHTML = `<div class="p-6 text-center text-xs text-slate-500">Đã từ chối bản vá.</div>`;
            document.getElementById("diff-badge").classList.add("hidden");
            showToast("Đã từ chối bản vá", "info");
        }

        // Terminal
        function logTerm(type, text) {
            terminalLogs.push({ type, text });
            if (terminalLogs.length > 400) terminalLogs.shift();
            renderTerminal();
        }

        function renderTerminal() {
            const out = document.getElementById("terminal-output");
            out.innerHTML = terminalLogs.map(l => {
                if (l.type === "cmd") return `<div><span class="text-emerald-400">py$</span> <span class="text-white">${escapeHtml(l.text)}</span></div>`;
                const cls = l.type === "ok" ? "text-emerald-400" : l.type === "err" ? "text-rose-400" : l.type === "warn" ? "text-amber-300" : "text-cyan-300";
                return `<div class="${cls} whitespace-pre-wrap">${escapeHtml(l.text)}</div>`;
            }).join("");
            out.scrollTop = out.scrollHeight;
        }

        function initTerminalInput() {
            const inp = document.getElementById("terminal-input");
            inp.addEventListener("keydown", e => {
                if (e.key === "Enter") {
                    const cmd = inp.value.trim();
                    inp.value = "";
                    if (cmd) {
                        termCmdHistory.push(cmd);
                        termHistIdx = termCmdHistory.length;
                        runTerminalCmd(cmd);
                    }
                } else if (e.key === "ArrowUp") {
                    if (termHistIdx > 0) { termHistIdx--; inp.value = termCmdHistory[termHistIdx] || ""; }
                } else if (e.key === "ArrowDown") {
                    if (termHistIdx < termCmdHistory.length - 1) { termHistIdx++; inp.value = termCmdHistory[termHistIdx] || ""; }
                    else { termHistIdx = termCmdHistory.length; inp.value = ""; }
                }
            });
        }

        function promptPipInstall() {
            const raw = prompt("Nhập tên thư viện Python muốn cài (cách nhau dấu cách):", "flask requests");
            if (!raw || !raw.trim()) return;
            runTerminalCmd(`pip install ${raw.trim()}`);
        }

        async function runTerminalCmd(cmd) {
            if (cmd === "clear") { clearTerminal(); return; }
            switchMidTab("terminal");
            logTerm("cmd", cmd);
            try {
                const res = await apiJson("/api/terminal", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ command: cmd }),
                });
                (res.lines || []).forEach(l => logTerm(l.type, l.text));
                if (res.refresh_files) await refreshFiles(false);
                if (res.open_preview) {
                    activeFile = res.open_preview;
                    openPreviewForActive(true, "/");
                }
            } catch (err) {
                logTerm("err", err.message);
            }
        }

        function clearTerminal() { terminalLogs = []; renderTerminal(); }
        function copyTerminalLogs() {
            copyText(terminalLogs.map(l => l.text).join("\n"));
            showToast("Đã copy log Terminal", "success");
        }

        function openCurrentMidFullscreen() {
            const m = document.getElementById("fullscreen-modal");
            const body = document.getElementById("fs-body");
            const title = document.getElementById("fs-title");
            const copyBtn = document.getElementById("fs-copy-btn");
            copyBtn.classList.add("hidden");
            body.innerHTML = "";

            if (activeMidTab === "preview" && lastPreviewData) {
                title.textContent = `Preview — ${lastPreviewData.path}`;
                if (lastPreviewData.kind === "html") {
                    const ifr = document.createElement("iframe");
                    ifr.sandbox = "allow-scripts";
                    ifr.className = "w-full h-full bg-white rounded-lg border-0";
                    ifr.srcdoc = lastPreviewData.content;
                    body.appendChild(ifr);
                } else if (lastPreviewData.kind === "markdown") {
                    body.innerHTML = `<div class="p-4 text-sm markdown-body">${marked.parse(lastPreviewData.content || "")}</div>`;
                } else {
                    copyBtn.classList.remove("hidden");
                    body.innerHTML = `<pre class="p-3 font-mono text-xs text-emerald-300 whitespace-pre-wrap">${escapeHtml(lastPreviewData.content || "")}</pre>`;
                }
            } else if (activeMidTab === "fullcode") {
                title.textContent = `Full Code — ${lastFullCodeName}`;
                copyBtn.classList.remove("hidden");
                const pre = document.createElement("pre");
                pre.className = "fullcode-pre p-3";
                const c = document.createElement("code");
                c.className = "language-python";
                c.textContent = lastFullCodeText;
                pre.appendChild(c);
                body.appendChild(pre);
                hljs.highlightElement(c);
            } else if (activeMidTab === "diff" && lastDiffState) {
                title.textContent = `Diff — ${lastDiffState.path}`;
                body.innerHTML = renderDiffHtml(lastDiffState.diff || "");
            } else {
                title.textContent = "Terminal Logs";
                copyBtn.classList.remove("hidden");
                body.innerHTML = `<pre class="p-3 font-mono text-xs text-cyan-200 whitespace-pre-wrap">${escapeHtml(terminalLogs.map(l => l.text).join("\n"))}</pre>`;
            }
            m.classList.remove("hidden");
            m.classList.add("flex");
        }

        function copyFullscreenContent() {
            const text = activeMidTab === "fullcode" ? lastFullCodeText
                : activeMidTab === "preview" ? (lastPreviewData?.content || "")
                : terminalLogs.map(l => l.text).join("\n");
            copyText(text);
            showToast("Đã copy!", "success");
        }

        // ============================================================
        // AI CHAT (MEOAI.TOP + TOOL CALLING + ZIP/FILE ATTACHMENTS)
        // ============================================================
        function initAIWelcome() {
            const box = document.getElementById("ai-messages");
            box.innerHTML = "";
            appendUserOrAssistantBubble("assistant",
`Chào bạn! Tôi là **HuyDaiXuCoderPython** (powered by **meoai.top**) 🐍

Tính năng nổi bật:
- **Chỉ hỗ trợ Python** (FastAPI, Flask, bot, script, thuật toán, web preview)
- **Mở file ra sửa từng dòng** (\`open_file\` → \`edit_file_lines\`), **không ghi lại toàn bộ file** + nút **Hoàn tác / Diff**
- **Đọc file \`.zip\` & upload file/ảnh lỗi** ngay trong khung chat (nút 📎 hoặc kéo thả)
- **Preview & Full Code** ở cột giữa

Hãy thử nhắn: *"Mở main.py và thêm dòng trạng thái CPU/RAM giả lập vào thẻ card"* hoặc đính kèm file \`.zip\` Python!`
            );
        }

        function setAIMode(mode, persist = true) {
            aiMode = mode;
            if (persist) saveUserPrefs();
            document.getElementById("mode-patch-btn").className = mode === "patch"
                ? "px-2 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                : "px-2 py-0.5 rounded-full text-[10px] font-semibold bg-white/5 text-slate-400 border border-white/10 hover:text-white";
            document.getElementById("mode-ask-btn").className = mode === "ask"
                ? "px-2 py-0.5 rounded-full text-[10px] font-semibold bg-cyan-500/20 text-cyan-300 border border-cyan-400/40"
                : "px-2 py-0.5 rounded-full text-[10px] font-semibold bg-white/5 text-slate-400 border border-white/10 hover:text-white";
        }

        function initAIInput() {
            const ta = document.getElementById("ai-input");
            ta.addEventListener("input", () => {
                ta.style.height = "auto";
                ta.style.height = Math.min(ta.scrollHeight, 96) + "px";
            });
            ta.addEventListener("keydown", e => {
                if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    handleSendAI();
                }
            });
            ta.addEventListener("paste", async e => {
                const items = e.clipboardData?.items || [];
                const files = [];
                for (const it of items) {
                    if (it.kind === "file") {
                        const f = it.getAsFile();
                        if (f) files.push(f);
                    }
                }
                if (files.length > 0) {
                    e.preventDefault();
                    await uploadFilesForChat(files);
                }
            });
        }

        function sendQuickPrompt(txt) {
            document.getElementById("ai-input").value = txt;
            handleSendAI();
        }

        // Drag & drop files/ZIP into AI Chat
        function onChatDragOver(e) {
            e.preventDefault();
            document.getElementById("col-right").classList.add("drop-active");
        }
        function onChatDragLeave(e) {
            if (e.currentTarget.contains(e.relatedTarget)) return;
            document.getElementById("col-right").classList.remove("drop-active");
        }
        async function onChatDrop(e) {
            e.preventDefault();
            document.getElementById("col-right").classList.remove("drop-active");
            if (e.dataTransfer?.files?.length) await uploadFilesForChat(e.dataTransfer.files);
        }

        async function handleChatFileSelect(e) {
            if (e.target.files?.length) {
                await uploadFilesForChat(e.target.files);
                e.target.value = "";
            }
        }

        async function uploadFilesForChat(fileList) {
            if (!fileList || fileList.length === 0) return;
            showToast("Đang đọc tệp / giải nén ZIP (Anti-403)...", "info");
            try {
                const encoded = await encodeFilesPayload(fileList);
                let res;
                try {
                    res = await apiJson("/api/inspect-upload-b64", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ files: encoded }),
                    });
                } catch (b64Err) {
                    const fd = new FormData();
                    for (const f of fileList) fd.append("files", f);
                    res = await apiJson("/api/inspect-upload", { method: "POST", body: fd });
                }
                (res.attachments || []).forEach(a => chatAttachments.push(a));
                renderChatAttachments();
                showToast(`Đã đính kèm ${res.attachments.length} tệp để hỏi AI!`, "success");
            } catch (err) {
                showToast("Lỗi đính kèm: " + err.message, "err");
            }
        }

        function renderChatAttachments() {
            const box = document.getElementById("chat-attachments");
            if (chatAttachments.length === 0) {
                box.classList.add("hidden");
                box.innerHTML = "";
                return;
            }
            box.classList.remove("hidden");
            box.innerHTML = "";
            chatAttachments.forEach((att, idx) => {
                const chip = document.createElement("div");
                chip.className = "w-full rounded-lg bg-white/[0.04] border border-cyan-400/25 p-1.5 text-[10.5px]";
                if (att.kind === "zip") {
                    const listHtml = (att.file_list || []).slice(0, 20).map(f =>
                        `<div class="flex justify-between font-mono text-[9.5px] ${f.syntax_ok ? "text-slate-300" : "text-rose-300"}"><span class="truncate">${escapeHtml(f.path)}</span><span>${f.lines}L${!f.syntax_ok ? " ⚠" : ""}</span></div>`
                    ).join("");
                    chip.innerHTML = `
                        <div class="flex items-center justify-between gap-1">
                            <div class="flex items-center gap-1 min-w-0">
                                <span>📦</span>
                                <strong class="text-cyan-200 truncate">${escapeHtml(att.name)}</strong>
                                <span class="text-[9.5px] font-mono text-emerald-300 shrink-0">${att.python_count} .py / ${att.file_count} file</span>
                                ${att.error_count ? `<span class="text-[9px] px-1 rounded bg-rose-500/25 text-rose-300">${att.error_count} lỗi</span>` : ""}
                            </div>
                            <button onclick="removeChatAttachment(${idx})" class="text-slate-400 hover:text-rose-400 px-1">×</button>
                        </div>
                        <div class="flex items-center gap-1.5 mt-1">
                            <button onclick="loadAttachmentToWorkspace('${att.id}', 'replace')" class="px-1.5 py-0.5 rounded bg-purple-500/20 hover:bg-purple-500/35 border border-purple-400/30 text-purple-200 text-[9.5px]">Mở vào WS (Thay)</button>
                            <button onclick="loadAttachmentToWorkspace('${att.id}', 'merge')" class="px-1.5 py-0.5 rounded bg-cyan-500/15 hover:bg-cyan-500/30 border border-cyan-400/30 text-cyan-200 text-[9.5px]">Gộp vào WS</button>
                            <details class="flex-1 text-right">
                                <summary class="cursor-pointer text-[9.5px] text-slate-400 hover:text-white inline">Xem file (${att.file_count})</summary>
                                <div class="mt-1 p-1.5 rounded bg-black/50 text-left max-h-24 overflow-y-auto space-y-0.5">${listHtml}</div>
                            </details>
                        </div>
                    `;
                } else if (att.kind === "image") {
                    chip.innerHTML = `
                        <div class="flex items-center justify-between gap-2">
                            <div class="flex items-center gap-1.5 min-w-0">
                                <img src="${att.data_url}" class="w-7 h-7 object-cover rounded border border-white/15">
                                <span class="text-slate-200 truncate font-mono">${escapeHtml(att.name)}</span>
                            </div>
                            <button onclick="removeChatAttachment(${idx})" class="text-slate-400 hover:text-rose-400 px-1">×</button>
                        </div>
                    `;
                } else {
                    chip.innerHTML = `
                        <div class="flex items-center justify-between gap-1">
                            <div class="flex items-center gap-1 min-w-0">
                                <span>${att.is_python ? "🐍" : "📄"}</span>
                                <span class="font-mono text-cyan-200 truncate">${escapeHtml(att.name)}</span>
                                <span class="text-[9.5px] text-slate-500">${att.lines}L</span>
                                ${!att.syntax_ok ? `<span class="text-[9px] text-rose-300">Lỗi</span>` : ""}
                            </div>
                            <div class="flex items-center gap-1 shrink-0">
                                <button onclick="loadAttachmentToWorkspace('${att.id}', 'merge')" class="px-1.5 py-0.5 rounded bg-cyan-500/15 hover:bg-cyan-500/30 text-cyan-200 text-[9px]">+WS</button>
                                <button onclick="removeChatAttachment(${idx})" class="text-slate-400 hover:text-rose-400 px-1">×</button>
                            </div>
                        </div>
                    `;
                }
                box.appendChild(chip);
            });
        }

        function removeChatAttachment(idx) {
            chatAttachments.splice(idx, 1);
            renderChatAttachments();
        }

        async function loadAttachmentToWorkspace(attId, mode = "merge") {
            try {
                const res = await apiJson(`/api/inspect-upload/${attId}/load`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ mode, flat: false }),
                });
                await refreshFiles(true);
                showToast(`Đã nhập ${res.imported.length} file vào Workspace!`, "success");
            } catch (err) {
                showToast(err.message, "err");
            }
        }

        function askAIToFixSyntax() {
            const msg = `File ${activeFile} đang bị SyntaxError tại dòng ${activeSyntax.line || "?"}: ${activeSyntax.error}. Hãy mở file ${activeFile} và vá đúng dòng lỗi đó.`;
            sendQuickPrompt(msg);
        }

        function stopAIStream() {
            if (streamAbortController) {
                streamAbortController.abort();
                streamAbortController = null;
            }
        }

        async function handleSendAI() {
            if (isStreaming) return;
            const ta = document.getElementById("ai-input");
            const text = ta.value.trim();
            if (!text && chatAttachments.length === 0) return;
            if (isDirty) await saveActiveFile();

            const finalText = text || "Hãy đọc kỹ file / ZIP tôi vừa đính kèm và tóm tắt cấu trúc cùng các lỗi/điểm cần lưu ý.";
            const usedAttachments = [...chatAttachments];
            const attIds = usedAttachments.map(a => a.id);

            ta.value = "";
            ta.style.height = "auto";
            chatAttachments = [];
            renderChatAttachments();

            // Render user bubble with attachment badges
            let displayUser = finalText;
            if (usedAttachments.length) {
                const tags = usedAttachments.map(a => `[${a.kind === "zip" ? "ZIP" : a.kind === "image" ? "Ảnh" : "File"}: ${a.name}]`).join(" ");
                displayUser = `${tags}\n${finalText}`;
            }
            appendUserOrAssistantBubble("user", displayUser);
            chatMessages.push({ role: "user", content: finalText, display: displayUser, ts: Date.now() });
            saveCurrentSession();

            // Prepare assistant live container
            const box = document.getElementById("ai-messages");
            const wrap = document.createElement("div");
            wrap.className = "flex flex-col items-start w-full";
            const card = document.createElement("div");
            card.className = "w-full max-w-[98%] px-3 py-2.5 rounded-2xl rounded-tl-sm bg-white/[0.04] border border-white/10 text-slate-200 space-y-2 overflow-hidden";
            const stepsBox = document.createElement("div");
            stepsBox.className = "space-y-1.5";
            const textBox = document.createElement("div");
            textBox.className = "markdown-body";
            const statusLine = document.createElement("div");
            statusLine.className = "flex items-center gap-1.5 text-[10px] text-slate-400";
            statusLine.innerHTML = `<span class="w-1.5 h-1.5 rounded-full bg-purple-400 dot-pulse"></span><span class="w-1.5 h-1.5 rounded-full bg-cyan-400 dot-pulse"></span><span class="w-1.5 h-1.5 rounded-full bg-emerald-400 dot-pulse"></span><span>HuyDaiXu AI đang xử lý...</span>`;
            const footerMeta = document.createElement("div");
            footerMeta.className = "hidden text-[9.5px] font-mono text-slate-500 pt-1 border-t border-white/5";

            card.appendChild(stepsBox);
            card.appendChild(textBox);
            card.appendChild(statusLine);
            card.appendChild(footerMeta);
            wrap.appendChild(card);
            box.appendChild(wrap);
            box.scrollTop = box.scrollHeight;

            isStreaming = true;
            document.getElementById("ai-send-btn").classList.add("hidden");
            document.getElementById("ai-stop-btn").classList.remove("hidden");
            streamAbortController = new AbortController();

            const toolPillMap = {};
            let accumulatedText = "";

            try {
                const resp = await fetch("/api/chat/stream", {
                    method: "POST",
                    headers: getAuthHeaders({ "Content-Type": "application/json" }),
                    signal: streamAbortController.signal,
                    body: JSON.stringify({
                        messages: chatMessages,
                        model: document.getElementById("ai-model-select").value,
                        active_file: activeFile,
                        mode: aiMode,
                        review_mode: document.getElementById("review-mode-toggle").checked,
                        power_mode: document.getElementById("power-mode-toggle").checked,
                        attachment_ids: attIds,
                        terminal_logs: terminalLogs.slice(-25).map(l => l.text).join("\n"),
                    }),
                });
                if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

                const reader = resp.body.getReader();
                const decoder = new TextDecoder("utf-8");
                let buffer = "";

                while (true) {
                    const { value, done } = await reader.read();
                    if (done) break;
                    buffer += decoder.decode(value, { stream: true });
                    const chunks = buffer.split("\n\n");
                    buffer = chunks.pop() || "";

                    for (const chunk of chunks) {
                        const line = chunk.split("\n").find(l => l.startsWith("data: "));
                        if (!line) continue;
                        let ev;
                        try { ev = JSON.parse(line.slice(6)); } catch (e) { continue; }

                        if (ev.type === "thinking") {
                            const det = document.createElement("details");
                            det.className = "rounded-lg bg-purple-500/10 border border-purple-400/20 px-2 py-1 text-[10px]";
                            det.innerHTML = `<summary class="cursor-pointer text-purple-300 font-semibold select-none">🧠 Suy nghĩ (bước ${ev.step})</summary><div class="mt-1 text-slate-400 whitespace-pre-wrap max-h-36 overflow-y-auto">${escapeHtml(ev.text)}</div>`;
                            stepsBox.appendChild(det);
                        } else if (ev.type === "tool_start") {
                            const pill = document.createElement("div");
                            pill.className = "flex items-center justify-between gap-2 px-2 py-1 rounded-lg bg-black/40 border border-white/10 text-[10px] font-mono text-cyan-200";
                            const label = formatToolLabel(ev.name, ev.args);
                            pill.innerHTML = `<span class="truncate">⏳ ${escapeHtml(label)}</span>`;
                            toolPillMap[ev.id] = pill;
                            stepsBox.appendChild(pill);
                        } else if (ev.type === "tool_end") {
                            const pill = toolPillMap[ev.id];
                            if (pill) {
                                pill.className = `flex items-center justify-between gap-2 px-2 py-1 rounded-lg border text-[10px] font-mono ${
                                    ev.ok ? "bg-emerald-500/10 border-emerald-500/25 text-emerald-200" : "bg-rose-500/10 border-rose-500/25 text-rose-200"
                                }`;
                                pill.innerHTML = `<span class="truncate">${ev.ok ? "✓" : "⚠"} ${escapeHtml(ev.name)}</span>`;
                            }
                        } else if (ev.type === "file_opened") {
                            // Live open the file AI is reading!
                            await openFile(ev.path);
                            const info = document.createElement("div");
                            info.className = "text-[9.5px] font-mono text-sky-300 px-1";
                            info.textContent = `↳ Đã mở ${ev.path} (dòng ${ev.start_line}–${ev.end_line}/${ev.total_lines})`;
                            stepsBox.appendChild(info);
                        } else if (ev.type === "file_patched") {
                            await refreshFiles(false);
                            await openFile(ev.path, ev.changed_lines || []);
                            const pb = document.getElementById("patch-banner");
                            document.getElementById("patch-banner-text").textContent = `AI đã vá ${ev.path} (+${ev.added}/-${ev.removed}): ${ev.summary}`;
                            pb.classList.remove("hidden");
                            showDiffInMidTab({ path: ev.path, diff: ev.diff, added: ev.added, removed: ev.removed, summary: ev.summary, staged: false });
                            stepsBox.appendChild(buildInlineDiffCard(ev, false));
                            logTerm("ok", `[AI PATCH] ${ev.path} (+${ev.added}/-${ev.removed}) — ${ev.summary}`);
                        } else if (ev.type === "staged_patch") {
                            showDiffInMidTab({ path: ev.path, diff: ev.diff, added: ev.added, removed: ev.removed, summary: ev.summary, edits: ev.edits, staged: true });
                            stepsBox.appendChild(buildInlineDiffCard(ev, true));
                        } else if (ev.type === "staged_create") {
                            const card = document.createElement("div");
                            card.className = "rounded-xl border border-purple-400/40 bg-purple-950/15 p-2 space-y-1.5 text-[10px] font-mono";
                            card.innerHTML = `<div class="text-purple-200 font-bold">CHỜ DUYỆT TẠO FILE: ${escapeHtml(ev.path)} (${ev.lines} dòng)</div>`;
                            const btns = document.createElement("div");
                            btns.className = "flex justify-end gap-1.5";
                            const okBtn = document.createElement("button");
                            okBtn.className = "px-2 py-0.5 rounded bg-emerald-500/25 hover:bg-emerald-500/40 text-emerald-200 font-semibold";
                            okBtn.textContent = "✓ Tạo file";
                            okBtn.onclick = async () => {
                                try {
                                    await apiJson("/api/file", {
                                        method: "POST",
                                        headers: { "Content-Type": "application/json" },
                                        body: JSON.stringify({ path: ev.path, content: ev.content || "" }),
                                    });
                                    await refreshFiles(false);
                                    await openFile(ev.path);
                                    okBtn.disabled = true;
                                    okBtn.textContent = "Đã tạo ✓";
                                    showToast(`Đã tạo ${ev.path}`, "success");
                                } catch (err) {
                                    showToast(err.message, "err");
                                }
                            };
                            btns.appendChild(okBtn);
                            card.appendChild(btns);
                            stepsBox.appendChild(card);
                        } else if (ev.type === "file_created") {
                            await refreshFiles(false);
                            await openFile(ev.path);
                            const info = document.createElement("div");
                            info.className = "px-2 py-1 rounded-lg bg-emerald-500/10 border border-emerald-500/30 text-[10px] font-mono text-emerald-200";
                            info.textContent = `✨ Đã tạo file mới: ${ev.path} (${ev.lines} dòng)`;
                            stepsBox.appendChild(info);
                        } else if (ev.type === "pip_installed") {
                            await refreshFiles(false);
                            const info = document.createElement("div");
                            info.className = `px-2 py-1 rounded-lg border text-[10px] font-mono ${ev.ok ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-200" : "bg-rose-500/10 border-rose-500/30 text-rose-200"}`;
                            info.textContent = `${ev.ok ? "📦 Đã cài" : "⚠ Lỗi cài"}: ${(ev.packages || []).join(", ")}`;
                            stepsBox.appendChild(info);
                            logTerm(ev.ok ? "ok" : "err", `[AI PIP] ${(ev.packages || []).join(", ")}`);
                        } else if (ev.type === "python_ran") {
                            const info = document.createElement("div");
                            info.className = `px-2 py-1 rounded-lg border text-[10px] font-mono ${ev.ok ? "bg-cyan-500/10 border-cyan-400/25 text-cyan-200" : "bg-rose-500/10 border-rose-500/25 text-rose-200"}`;
                            info.textContent = `▶ Chạy ${ev.path}: exit=${ev.returncode} (${ev.duration_ms}ms)`;
                            stepsBox.appendChild(info);
                            if (ev.stdout) logTerm("ok", `[AI RUN ${ev.path}] ${ev.stdout.trim().slice(0, 300)}`);
                            if (ev.stderr) logTerm("err", `[AI RUN ERR] ${ev.stderr.trim().slice(0, 300)}`);
                        } else if (ev.type === "progress") {
                            const p = document.createElement("div");
                            p.className = "text-[10.5px] text-slate-300 italic px-1";
                            p.textContent = ev.text;
                            stepsBox.appendChild(p);
                        } else if (ev.type === "text") {
                            accumulatedText += (accumulatedText ? "\n\n" : "") + ev.text;
                            textBox.innerHTML = marked.parse(accumulatedText);
                            attachCodeBlockButtons(textBox);
                        } else if (ev.type === "error") {
                            textBox.innerHTML += `<div class="p-2 rounded-lg bg-rose-500/15 border border-rose-500/30 text-rose-300 text-[11px]">⚠ ${escapeHtml(ev.message)}</div>`;
                        } else if (ev.type === "done") {
                            const u = ev.usage || {};
                            footerMeta.classList.remove("hidden");
                            footerMeta.textContent = `${ev.model} • ${ev.steps} bước` + (u.total_tokens ? ` • ${u.total_tokens} tok` : "") + (u.prompt_cache_hit_tokens ? ` (cache ${u.prompt_cache_hit_tokens})` : "");
                        }
                        box.scrollTop = box.scrollHeight;
                    }
                }
                if (accumulatedText) {
                    chatMessages.push({ role: "assistant", content: accumulatedText, ts: Date.now() });
                    saveCurrentSession();
                }
            } catch (err) {
                if (err.name === "AbortError") {
                    textBox.innerHTML += `<div class="text-[10.5px] text-amber-300 mt-1">⏹ Đã dừng bởi người dùng.</div>`;
                } else {
                    textBox.innerHTML += `<div class="p-2 rounded-lg bg-rose-500/15 border border-rose-500/30 text-rose-300 text-[11px]">⚠ Lỗi: ${escapeHtml(err.message)}</div>`;
                }
            } finally {
                statusLine.remove();
                isStreaming = false;
                streamAbortController = null;
                document.getElementById("ai-send-btn").classList.remove("hidden");
                document.getElementById("ai-stop-btn").classList.add("hidden");
                box.scrollTop = box.scrollHeight;
            }
        }

        function formatToolLabel(name, args) {
            if (name === "open_file") return `open_file("${args.path || ""}", ${args.start_line || 1}..${args.end_line || 450})`;
            if (name === "edit_file_lines") return `edit_file_lines("${args.path || ""}", ${(args.edits || []).length} hunks)`;
            if (name === "create_file") return `create_file("${args.path || ""}")`;
            if (name === "delete_file") return `delete_file("${args.path || ""}")`;
            if (name === "rename_file") return `rename_file("${args.old_path || ""}" → "${args.new_path || ""}")`;
            if (name === "get_file_outline") return `outline("${args.path || ""}")`;
            if (name === "workspace_diagnostics") return "workspace_diagnostics()";
            if (name === "read_attachment") return `read_attachment("${args.path || args.attachment_id || ""}")`;
            if (name === "search_in_files") return `search("${args.query || ""}")`;
            if (name === "check_python_syntax") return `check_syntax("${args.path || ""}")`;
            if (name === "pip_install") return `pip_install(${JSON.stringify(args.packages || [])})`;
            if (name === "run_python") return `run_python("${args.path || ""}")`;
            return name;
        }

        function buildInlineDiffCard(ev, staged) {
            const card = document.createElement("div");
            card.className = `rounded-xl border overflow-hidden ${staged ? "border-purple-400/40 bg-purple-950/15" : "border-emerald-500/35 bg-emerald-950/15"}`;
            const shortDiff = (ev.diff || "").split("\n").slice(0, 18).join("\n");
            const truncated = (ev.diff || "").split("\n").length > 18;
            const synTxt = ev.syntax && !ev.syntax.ok ? `<span class="text-rose-300">⚠ L${ev.syntax.line}</span>` : `<span class="text-emerald-300">AST OK</span>`;
            card.innerHTML = `
                <div class="px-2 py-1.5 bg-black/40 border-b border-white/10 flex items-center justify-between gap-1 text-[10px] font-mono">
                    <div class="truncate">
                        <span class="${staged ? "text-purple-300" : "text-emerald-300"} font-bold">${staged ? "CHỜ DUYỆT" : "ĐÃ VÁ"}</span>
                        <span class="text-white ml-1">${escapeHtml(ev.path)}</span>
                        <span class="text-emerald-400 ml-1">+${ev.added}</span>
                        <span class="text-rose-400">-${ev.removed}</span>
                    </div>
                    ${synTxt}
                </div>
                <div class="px-2 py-1 text-[10px] text-slate-300 border-b border-white/5">${escapeHtml(ev.summary || "")}</div>
                <div class="max-h-40 overflow-auto bg-[#05080f] py-1">${renderDiffHtml(shortDiff)}${truncated ? `<div class="px-2 py-0.5 text-[9.5px] text-slate-500">... bấm "Xem Diff" để xem hết</div>` : ""}</div>
                <div class="px-2 py-1.5 bg-black/30 flex items-center justify-end gap-1.5">
                </div>
            `;
            const footer = card.lastElementChild;

            const openBtn = document.createElement("button");
            openBtn.className = "px-1.5 py-0.5 rounded bg-white/10 hover:bg-white/20 text-[9.5px] text-slate-200";
            openBtn.textContent = "Mở file";
            openBtn.onclick = () => { openFile(ev.path, ev.changed_lines || []); if (window.innerWidth < 768) setMobileView("col-left"); };
            footer.appendChild(openBtn);

            const diffBtn = document.createElement("button");
            diffBtn.className = "px-1.5 py-0.5 rounded bg-cyan-500/20 hover:bg-cyan-500/35 text-[9.5px] text-cyan-200";
            diffBtn.textContent = "Xem Diff";
            diffBtn.onclick = () => { showDiffInMidTab({ ...ev, staged }); if (window.innerWidth < 768) setMobileView("col-mid"); };
            footer.appendChild(diffBtn);

            if (staged) {
                const accBtn = document.createElement("button");
                accBtn.className = "px-2 py-0.5 rounded bg-emerald-500/25 hover:bg-emerald-500/40 text-[9.5px] text-emerald-200 font-semibold";
                accBtn.textContent = "✓ Chấp nhận";
                accBtn.onclick = () => applyStagedPatch(ev);
                footer.appendChild(accBtn);
            } else {
                const undoBtn = document.createElement("button");
                undoBtn.className = "px-1.5 py-0.5 rounded bg-amber-500/20 hover:bg-amber-500/35 text-[9.5px] text-amber-200";
                undoBtn.textContent = "↶ Hoàn tác";
                undoBtn.onclick = () => undoActiveFile(ev.path);
                footer.appendChild(undoBtn);
            }
            return card;
        }

        function appendUserOrAssistantBubble(role, content) {
            const box = document.getElementById("ai-messages");
            const wrap = document.createElement("div");
            wrap.className = `flex flex-col ${role === "user" ? "items-end" : "items-start"}`;
            if (role === "user") {
                wrap.innerHTML = `<div class="max-w-[92%] px-3 py-2 rounded-2xl rounded-tr-sm bg-gradient-to-r from-cyan-500/25 to-purple-500/25 border border-cyan-400/30 text-slate-100 leading-relaxed whitespace-pre-wrap break-words">${escapeHtml(content)}</div>`;
            } else {
                const div = document.createElement("div");
                div.className = "max-w-[96%] w-full px-3 py-2.5 rounded-2xl rounded-tl-sm bg-white/[0.04] border border-white/10 text-slate-200 markdown-body overflow-x-auto";
                div.innerHTML = marked.parse(content);
                attachCodeBlockButtons(div);
                wrap.appendChild(div);
            }
            box.appendChild(wrap);
            box.scrollTop = box.scrollHeight;
        }

        function attachCodeBlockButtons(container) {
            container.querySelectorAll("pre").forEach(pre => {
                if (pre.dataset.enhanced) return;
                pre.dataset.enhanced = "1";
                const codeEl = pre.querySelector("code");
                const codeText = codeEl ? codeEl.innerText : pre.innerText;
                const bar = document.createElement("div");
                bar.className = "flex items-center justify-end gap-1.5 px-2 py-1 bg-white/[0.05] border-b border-white/10";
                const copyBtn = document.createElement("button");
                copyBtn.className = "text-[9.5px] font-mono text-cyan-300 hover:text-white px-1.5 py-0.5 rounded bg-cyan-500/10";
                copyBtn.textContent = "Copy";
                copyBtn.onclick = () => { copyText(codeText); showToast("Đã copy code!", "success"); };
                bar.appendChild(copyBtn);
                pre.prepend(bar);
            });
        }

        // ============================================================
        // LOCALSTORAGE CHAT HISTORY & PREFERENCES MANAGER (v6.0 ULTRA)
        // ============================================================
        function loadUserPrefs() {
            try {
                const raw = localStorage.getItem(LS_PREFS);
                if (!raw) return;
                const p = JSON.parse(raw);
                if (p.aiMode === "ask" || p.aiMode === "patch") setAIMode(p.aiMode, false);
                if (typeof p.powerMode === "boolean") {
                    const el = document.getElementById("power-mode-toggle");
                    if (el) el.checked = p.powerMode;
                }
                if (typeof p.reviewMode === "boolean") {
                    const el = document.getElementById("review-mode-toggle");
                    if (el) el.checked = p.reviewMode;
                }
            } catch (e) {}
            ["power-mode-toggle", "review-mode-toggle", "ai-model-select"].forEach(id => {
                const el = document.getElementById(id);
                if (el && !el.dataset.prefBound) {
                    el.dataset.prefBound = "1";
                    el.addEventListener("change", saveUserPrefs);
                }
            });
        }

        function saveUserPrefs() {
            try {
                const prefs = {
                    aiMode,
                    powerMode: document.getElementById("power-mode-toggle")?.checked ?? true,
                    reviewMode: document.getElementById("review-mode-toggle")?.checked ?? false,
                    model: document.getElementById("ai-model-select")?.value || "",
                };
                localStorage.setItem(LS_PREFS, JSON.stringify(prefs));
            } catch (e) {}
        }

        function applySavedModelPref() {
            try {
                const p = JSON.parse(localStorage.getItem(LS_PREFS) || "{}");
                const sel = document.getElementById("ai-model-select");
                if (p.model && sel && [...sel.options].some(o => o.value === p.model)) {
                    sel.value = p.model;
                }
            } catch (e) {}
        }

        function readSessionsFromStorage() {
            try {
                const raw = localStorage.getItem(LS_SESSIONS);
                const arr = raw ? JSON.parse(raw) : [];
                return Array.isArray(arr) ? arr : [];
            } catch (e) {
                return [];
            }
        }

        function writeSessionsToStorage() {
            let list = savedSessions.slice(0, MAX_SAVED_SESSIONS);
            while (list.length >= 0) {
                try {
                    localStorage.setItem(LS_SESSIONS, JSON.stringify(list));
                    savedSessions = list;
                    break;
                } catch (e) {
                    if (list.length <= 1) break;
                    list = list.slice(0, list.length - 1);
                }
            }
            try {
                localStorage.setItem(LS_ACTIVE_SESSION, currentSessionId || "");
            } catch (e) {}
            updateHistoryBadge();
        }

        function updateHistoryBadge() {
            const el = document.getElementById("chat-history-count");
            if (el) el.textContent = String(savedSessions.length);
        }

        function genSessionId() {
            return "s_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 7);
        }

        function makeSessionTitle(msgs) {
            const firstUser = (msgs || []).find(m => m.role === "user");
            if (!firstUser) return "Cuộc trò chuyện mới";
            const clean = String(firstUser.content || "").replace(/\s+/g, " ").trim();
            return clean.length > 44 ? clean.slice(0, 44) + "…" : (clean || "Cuộc trò chuyện mới");
        }

        function initChatHistoryStorage() {
            savedSessions = readSessionsFromStorage();
            const activeId = localStorage.getItem(LS_ACTIVE_SESSION) || "";
            const found = savedSessions.find(s => s.id === activeId) || savedSessions[0];
            if (found && Array.isArray(found.messages) && found.messages.length > 0) {
                currentSessionId = found.id;
                chatMessages = found.messages.slice(-MAX_MSGS_PER_SESSION);
                renderCurrentSessionMessages();
            } else {
                currentSessionId = genSessionId();
                chatMessages = [];
                initAIWelcome();
            }
            updateHistoryBadge();
        }

        function renderCurrentSessionMessages() {
            initAIWelcome();
            chatMessages.forEach(m => {
                if (m.role === "user" || m.role === "assistant") {
                    appendUserOrAssistantBubble(m.role, m.display || m.content || "");
                }
            });
        }

        function saveCurrentSession() {
            if (!currentSessionId) currentSessionId = genSessionId();
            if (!chatMessages || chatMessages.length === 0) return;
            const trimmed = chatMessages.slice(-MAX_MSGS_PER_SESSION);
            const existingIdx = savedSessions.findIndex(s => s.id === currentSessionId);
            const existing = existingIdx >= 0 ? savedSessions[existingIdx] : null;
            const sessionObj = {
                id: currentSessionId,
                title: (existing && existing.customTitle) ? existing.title : makeSessionTitle(trimmed),
                customTitle: Boolean(existing && existing.customTitle),
                updatedAt: Date.now(),
                messages: trimmed,
            };
            if (existingIdx >= 0) savedSessions.splice(existingIdx, 1);
            savedSessions.unshift(sessionObj);
            writeSessionsToStorage();
        }

        function startNewChatSession() {
            if (chatMessages.length > 0) saveCurrentSession();
            currentSessionId = genSessionId();
            chatMessages = [];
            try { localStorage.setItem(LS_ACTIVE_SESSION, currentSessionId); } catch (e) {}
            initAIWelcome();
            showToast("Đã tạo cuộc trò chuyện mới (cuộc cũ đã lưu)", "success");
        }

        function loadChatSession(id) {
            const s = savedSessions.find(x => x.id === id);
            if (!s) return;
            currentSessionId = s.id;
            chatMessages = Array.isArray(s.messages) ? s.messages.slice(-MAX_MSGS_PER_SESSION) : [];
            try { localStorage.setItem(LS_ACTIVE_SESSION, currentSessionId); } catch (e) {}
            renderCurrentSessionMessages();
            closeModal("chat-history-modal");
            showToast(`Đã mở lại: ${s.title}`, "info");
        }

        function renameChatSession(id) {
            const s = savedSessions.find(x => x.id === id);
            if (!s) return;
            const next = prompt("Đặt tên cuộc trò chuyện:", s.title);
            if (!next || !next.trim()) return;
            s.title = next.trim().slice(0, 80);
            s.customTitle = true;
            writeSessionsToStorage();
            renderChatHistoryList();
        }

        function deleteChatSession(id) {
            savedSessions = savedSessions.filter(x => x.id !== id);
            if (currentSessionId === id) {
                currentSessionId = genSessionId();
                chatMessages = [];
                initAIWelcome();
            }
            writeSessionsToStorage();
            renderChatHistoryList();
            showToast("Đã xóa 1 cuộc trò chuyện", "info");
        }

        function deleteAllChatSessions() {
            if (!confirm("Xóa toàn bộ lịch sử chat đã lưu trên trình duyệt?")) return;
            savedSessions = [];
            currentSessionId = genSessionId();
            chatMessages = [];
            writeSessionsToStorage();
            initAIWelcome();
            renderChatHistoryList();
            showToast("Đã xóa toàn bộ lịch sử chat", "info");
        }

        function openChatHistoryModal() {
            savedSessions = readSessionsFromStorage();
            renderChatHistoryList();
            const m = document.getElementById("chat-history-modal");
            m.classList.remove("hidden");
            m.classList.add("flex");
        }

        function renderChatHistoryList() {
            const box = document.getElementById("chat-history-list");
            if (!box) return;
            if (savedSessions.length === 0) {
                box.innerHTML = `<div class="p-6 text-center text-slate-500 text-xs">Chưa có cuộc trò chuyện nào được lưu.</div>`;
                return;
            }
            box.innerHTML = "";
            savedSessions.forEach(s => {
                const isAct = s.id === currentSessionId;
                const d = s.updatedAt ? new Date(s.updatedAt).toLocaleString("vi-VN") : "";
                const card = document.createElement("div");
                card.className = `rounded-xl p-2.5 border transition-all ${
                    isAct ? "bg-purple-500/15 border-purple-400/50" : "bg-white/[0.03] border-white/10 hover:border-cyan-400/35"
                }`;
                card.innerHTML = `
                    <div class="flex items-start justify-between gap-2">
                        <button onclick="loadChatSession('${escapeAttr(s.id)}')" class="text-left min-w-0 flex-1">
                            <div class="font-semibold text-slate-100 truncate text-[11.5px]">${escapeHtml(s.title)} ${isAct ? '<span class="text-[9px] px-1 rounded bg-emerald-500/20 text-emerald-300 ml-1">Đang mở</span>' : ''}</div>
                            <div class="text-[9.5px] font-mono text-slate-400 mt-0.5">${(s.messages || []).length} tin nhắn • ${escapeHtml(d)}</div>
                        </button>
                        <div class="flex items-center gap-1 shrink-0">
                            <button onclick="renameChatSession('${escapeAttr(s.id)}')" title="Đổi tên" class="p-1 rounded hover:bg-white/10 text-slate-400 hover:text-cyan-300">✎</button>
                            <button onclick="deleteChatSession('${escapeAttr(s.id)}')" title="Xóa" class="p-1 rounded hover:bg-rose-500/20 text-slate-400 hover:text-rose-300">✕</button>
                        </div>
                    </div>
                `;
                box.appendChild(card);
            });
        }

        function exportAllChatSessions(fmt = "md") {
            if (savedSessions.length === 0) {
                showToast("Chưa có lịch sử để xuất", "warn");
                return;
            }
            let content = "";
            let filename = "";
            if (fmt === "json") {
                content = JSON.stringify(savedSessions, null, 2);
                filename = "huydaixu_chat_history.json";
            } else {
                content = savedSessions.map(s => {
                    const header = `# ${s.title}\n(${new Date(s.updatedAt || Date.now()).toLocaleString("vi-VN")})\n`;
                    const body = (s.messages || []).map(m => `\n**${m.role === "user" ? "Bạn" : "HuyDaiXu AI"}:**\n${m.content}\n`).join("\n");
                    return header + body;
                }).join("\n\n---\n\n");
                filename = "huydaixu_chat_history.md";
            }
            const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
            const a = document.createElement("a");
            a.href = URL.createObjectURL(blob);
            a.download = filename;
            document.body.appendChild(a);
            a.click();
            a.remove();
            URL.revokeObjectURL(a.href);
            showToast(`Đã xuất ${filename}`, "success");
        }

        function clearAIChat() {
            if (chatMessages.length === 0) return;
            if (!confirm("Xóa nội dung cuộc trò chuyện hiện tại?")) return;
            chatMessages = [];
            savedSessions = savedSessions.filter(s => s.id !== currentSessionId);
            writeSessionsToStorage();
            initAIWelcome();
            showToast("Đã xóa hội thoại hiện tại", "info");
        }

        // ============================================================
        // SETTINGS & LAYOUT
        // ============================================================
        function openSettingsModal() {
            loadConfig();
            const m = document.getElementById("settings-modal");
            m.classList.remove("hidden");
            m.classList.add("flex");
        }

        async function saveApiSettings() {
            const b = document.getElementById("set-base-url").value.trim();
            const k = document.getElementById("set-api-key").value.trim();
            if (b) localStorage.setItem(LS_BASE, b); else localStorage.removeItem(LS_BASE);
            if (k) localStorage.setItem(LS_KEY, k); else localStorage.removeItem(LS_KEY);
            closeModal("settings-modal");
            await Promise.all([loadConfig(), loadModels()]);
            showToast("Đã lưu cấu hình API!", "success");
        }

        async function clearCustomApiSettings() {
            localStorage.removeItem(LS_KEY);
            localStorage.removeItem(LS_BASE);
            await Promise.all([loadConfig(), loadModels()]);
            showToast("Đã quay về cấu hình server mặc định", "info");
        }

        function setMobileView(target) {
            currentMobileView = target;
            const grid = document.getElementById("ide-grid");
            document.querySelectorAll(".mcol-btn").forEach(b => {
                b.className = b.dataset.mcol === target
                    ? "mcol-btn py-1 px-2 rounded text-[10.5px] font-semibold bg-cyan-500/20 text-cyan-200 border border-cyan-400/40" + (b.dataset.mcol === "all" ? "" : " flex-1")
                    : "mcol-btn py-1 px-2 rounded text-[10.5px] font-semibold bg-white/5 text-slate-400" + (b.dataset.mcol === "all" ? "" : " flex-1");
            });
            if (target === "all") {
                grid.classList.remove("mobile-single");
                grid.classList.add("mobile-3col");
                ["col-left", "col-mid", "col-right"].forEach(id => document.getElementById(id).classList.remove("mobile-hidden"));
            } else {
                grid.classList.add("mobile-single");
                grid.classList.remove("mobile-3col");
                ["col-left", "col-mid", "col-right"].forEach(id => document.getElementById(id).classList.toggle("mobile-hidden", id !== target));
            }
        }

        function resetLayout() {
            switchLeftMode("split");
            switchMidTab("preview");
            showToast("Đã khôi phục bố cục 3 cột đều (1/3 : 1/3 : 1/3)", "info");
        }

        function closeModal(id) {
            const m = document.getElementById(id);
            m.classList.add("hidden");
            m.classList.remove("flex");
        }

        // ============================================================
        // UTILS
        // ============================================================
        function formatBytes(b) {
            if (!b) return "0 B";
            if (b < 1024) return b + " B";
            if (b < 1024 * 1024) return (b / 1024).toFixed(1) + " KB";
            return (b / (1024 * 1024)).toFixed(2) + " MB";
        }

        function copyText(text) {
            if (navigator.clipboard && window.isSecureContext) {
                navigator.clipboard.writeText(text).catch(() => fallbackCopy(text));
            } else fallbackCopy(text);
        }

        function fallbackCopy(text) {
            const ta = document.createElement("textarea");
            ta.value = text;
            document.body.appendChild(ta);
            ta.select();
            document.execCommand("copy");
            document.body.removeChild(ta);
        }

        function escapeHtml(s) {
            return String(s ?? "").replace(/[&<>"']/g, m => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;" }[m]));
        }

        function escapeAttr(s) {
            return String(s ?? "").replace(/\\/g, "\\\\").replace(/'/g, "\\'");
        }

        function showToast(msg, type = "info") {
            const box = document.getElementById("toast-box");
            const el = document.createElement("div");
            const color = type === "success" ? "border-emerald-400/50 text-emerald-200"
                : type === "err" ? "border-rose-400/50 text-rose-200"
                : "border-cyan-400/50 text-cyan-200";
            el.className = `toast-anim glass-panel px-3 py-2 rounded-xl border ${color} text-[11px] font-medium shadow-xl max-w-xs`;
            el.textContent = msg;
            box.appendChild(el);
            setTimeout(() => el.remove(), 2900);
        }
    </script>
</body>
</html>

"""

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    return HTMLResponse(content=INDEX_HTML)


@app.get("/api/health")
async def health():
    files = list_workspace_files()
    return {
        "status": "ok",
        "app": "HuyDaiXuCoderPython",
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "workspace_files": len(files),
        "default_model": DEFAULT_MODEL,
        "has_api_key": bool(DEFAULT_API_KEY),
    }


@app.get("/api/config")
async def get_config(
    x_meoai_key: Optional[str] = Header(default=None),
    x_meoai_base_url: Optional[str] = Header(default=None),
):
    base, key = parse_api_credentials(x_meoai_key, x_meoai_base_url)
    return {
        "base_url": base,
        "default_model": DEFAULT_MODEL,
        "has_api_key": bool(key),
        "api_key_masked": mask_key(key),
        "using_custom_key": bool((x_meoai_key or "").strip()),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "python_only": True,
    }


@app.get("/api/models")
async def get_models(
    x_meoai_key: Optional[str] = Header(default=None),
    x_meoai_base_url: Optional[str] = Header(default=None),
):
    base, key = parse_api_credentials(x_meoai_key, x_meoai_base_url)
    now = time.time()
    key_hint = f"{base}|{mask_key(key)}"
    if MODEL_CACHE["key_hint"] == key_hint and (now - MODEL_CACHE["ts"]) < 180 and MODEL_CACHE["models"]:
        return {"models": MODEL_CACHE["models"], "source": "cache"}

    if not key:
        return {"models": FALLBACK_MODELS, "source": "fallback"}

    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            r = await client.get(
                f"{base}/models",
                headers={"Authorization": f"Bearer {key}", "User-Agent": "HuyDaiXuCoderPython/3.0"},
            )
            r.raise_for_status()
            raw = r.json().get("data", [])
            models = []
            for m in raw:
                models.append({
                    "id": m.get("id"),
                    "name": m.get("name") or m.get("id"),
                    "context_length": m.get("context_length") or m.get("context_window") or 128000,
                    "capabilities": m.get("capabilities") or {"vision": True, "reasoning": True, "tools": True},
                })
            if models:
                MODEL_CACHE.update({"ts": now, "models": models, "key_hint": key_hint})
                return {"models": models, "source": "live"}
    except Exception:
        pass
    return {"models": FALLBACK_MODELS, "source": "fallback"}


# ============================================================
# FILE EXPLORER & EDITOR API
# ============================================================
@app.get("/api/files")
async def api_list_files():
    return {"files": list_workspace_files()}


@app.get("/api/file")
async def api_read_file(path: str = Query(...)):
    ensure_workspace()
    norm, target = safe_resolve(path)
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy file '{norm}'.")
    if is_image_file(norm):
        mime = {
            ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp", ".gif": "image/gif",
        }.get(target.suffix.lower(), "application/octet-stream")
        b64 = base64.b64encode(target.read_bytes()).decode("ascii")
        return {
            "path": norm,
            "is_image": True,
            "is_python": False,
            "data_url": f"data:{mime};base64,{b64}",
            "size": target.stat().st_size,
            "lines": 0,
            "can_undo": False,
        }
    content = target.read_text(encoding="utf-8", errors="replace")
    syntax = check_python_syntax(content, norm) if is_python_file(norm) else {"ok": True, "error": None, "line": None}
    outline = extract_python_outline(content) if is_python_file(norm) else []
    return {
        "path": norm,
        "content": content,
        "is_python": is_python_file(norm),
        "is_image": False,
        "size": len(content.encode("utf-8")),
        "lines": content.count("\n") + (1 if content else 0),
        "syntax": syntax,
        "outline": outline,
        "can_undo": bool(UNDO_HISTORY.get(norm)),
    }


class SaveFileReq(BaseModel):
    path: str
    content: str
    allow_overwrite: bool = True


@app.post("/api/file")
async def api_save_file(req: SaveFileReq):
    ensure_workspace()
    norm, target = safe_resolve(req.path)
    if not is_allowed_filename(norm):
        raise HTTPException(
            status_code=400,
            detail=f"HuyDaiXuCoderPython chỉ hỗ trợ file Python & cấu hình liên quan (.py, .txt, .json, .md, .env, .html...). Không hỗ trợ '{Path(norm).suffix}'.",
        )
    if target.exists() and not req.allow_overwrite:
        raise HTTPException(status_code=409, detail=f"File '{norm}' đã tồn tại. Hãy dùng chỉnh sửa từng dòng.")
    if target.exists() and target.is_file() and not is_image_file(norm):
        push_undo(norm, target.read_text(encoding="utf-8", errors="replace"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(req.content, encoding="utf-8")
    syntax = check_python_syntax(req.content, norm) if is_python_file(norm) else {"ok": True, "error": None, "line": None}
    outline = extract_python_outline(req.content) if is_python_file(norm) else []
    return {
        "ok": True,
        "path": norm,
        "lines": req.content.count("\n") + (1 if req.content else 0),
        "syntax": syntax,
        "outline": outline,
        "can_undo": bool(UNDO_HISTORY.get(norm)),
    }


class PatchFileReq(BaseModel):
    path: str
    edits: List[Dict[str, Any]]
    dry_run: bool = False


@app.post("/api/file/patch")
async def api_patch_file(req: PatchFileReq):
    ensure_workspace()
    norm, target = safe_resolve(req.path)
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy file '{norm}'.")
    old_text = target.read_text(encoding="utf-8", errors="replace")
    new_text, err, applied = apply_surgical_edits(old_text, req.edits)
    if err:
        raise HTTPException(status_code=400, detail=err)
    diff_info = compute_diff_stats(old_text, new_text, norm)
    syntax = check_python_syntax(new_text, norm) if is_python_file(norm) else {"ok": True, "error": None, "line": None}
    if not req.dry_run:
        push_undo(norm, old_text)
        target.write_text(new_text, encoding="utf-8")
    return {
        "ok": True,
        "path": norm,
        "applied": applied,
        "diff": diff_info["diff"],
        "added": diff_info["added"],
        "removed": diff_info["removed"],
        "changed_lines": diff_info["changed_lines"],
        "syntax": syntax,
        "content": new_text,
        "can_undo": bool(UNDO_HISTORY.get(norm)),
        "dry_run": req.dry_run,
    }


@app.delete("/api/file")
async def api_delete_file(path: str = Query(...)):
    ensure_workspace()
    norm, target = safe_resolve(path)
    if not target.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy file.")
    target.unlink()
    UNDO_HISTORY.pop(norm, None)
    return {"ok": True, "deleted": norm}


class RenameFileReq(BaseModel):
    old_path: str
    new_path: str


@app.post("/api/file/rename")
async def api_rename_file(req: RenameFileReq):
    ensure_workspace()
    old_norm, old_target = safe_resolve(req.old_path)
    new_norm, new_target = safe_resolve(req.new_path)
    if not old_target.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy file gốc.")
    if not is_allowed_filename(new_norm):
        raise HTTPException(status_code=400, detail="Tên file mới không thuộc định dạng Python được hỗ trợ.")
    if new_target.exists():
        raise HTTPException(status_code=409, detail="File đích đã tồn tại.")
    new_target.parent.mkdir(parents=True, exist_ok=True)
    old_target.rename(new_target)
    if old_norm in UNDO_HISTORY:
        UNDO_HISTORY[new_norm] = UNDO_HISTORY.pop(old_norm)
    return {"ok": True, "old_path": old_norm, "new_path": new_norm}


class UndoReq(BaseModel):
    path: str


@app.post("/api/file/undo")
async def api_undo_file(req: UndoReq):
    ensure_workspace()
    norm, target = safe_resolve(req.path)
    stack = UNDO_HISTORY.get(norm)
    if not stack:
        raise HTTPException(status_code=400, detail=f"Không có lịch sử hoàn tác cho '{norm}'.")
    prev = stack.pop()
    target.write_text(prev, encoding="utf-8")
    syntax = check_python_syntax(prev, norm) if is_python_file(norm) else {"ok": True, "error": None, "line": None}
    return {
        "ok": True,
        "path": norm,
        "content": prev,
        "syntax": syntax,
        "can_undo": bool(stack),
    }


@app.get("/api/fullcode")
async def api_fullcode(scope: str = Query("project"), path: str = Query("")):
    ensure_workspace()
    if scope == "file" and path:
        norm, target = safe_resolve(path)
        if not target.exists():
            raise HTTPException(status_code=404, detail="Không tìm thấy file.")
        content = target.read_text(encoding="utf-8", errors="replace")
        return {
            "scope": "file",
            "title": norm,
            "code": content,
            "language": "python" if is_python_file(norm) else target.suffix.lstrip(".") or "text",
            "lines": content.count("\n") + (1 if content else 0),
            "bytes": len(content.encode("utf-8")),
            "file_count": 1,
        }

    blocks = []
    total_lines = 0
    total_bytes = 0
    count = 0
    for f in list_workspace_files():
        if f["is_image"]:
            continue
        p = WORKSPACE_DIR / f["path"]
        txt = p.read_text(encoding="utf-8", errors="replace")
        count += 1
        total_lines += f["lines"]
        total_bytes += f["size"]
        blocks.append(f"# {'=' * 60}\n# FILE: {f['path']} ({f['lines']} dòng)\n# {'=' * 60}\n{txt.rstrip()}\n")
    combined = "\n".join(blocks)
    return {
        "scope": "project",
        "title": f"Toàn bộ dự án ({count} file)",
        "code": combined,
        "language": "python",
        "lines": total_lines,
        "bytes": total_bytes,
        "file_count": count,
    }


class ResetReq(BaseModel):
    mode: str = "starter"  # "starter" | "empty"


@app.post("/api/workspace/reset")
async def api_reset_workspace(req: ResetReq):
    if WORKSPACE_DIR.exists():
        shutil.rmtree(WORKSPACE_DIR)
    UNDO_HISTORY.clear()
    ensure_workspace(seed_if_empty=(req.mode == "starter"))
    return {"ok": True, "files": list_workspace_files()}


# ============================================================
# UPLOAD (TO WORKSPACE & TO AI CHAT) + ZIP DOWNLOAD
# ============================================================
def flatten_unique_name(rel_name: str, used: set) -> str:
    base = Path(rel_name).name
    if base not in used:
        used.add(base)
        return base
    stem = Path(base).stem
    suffix = Path(base).suffix
    i = 2
    while f"{stem}_{i}{suffix}" in used:
        i += 1
    candidate = f"{stem}_{i}{suffix}"
    used.add(candidate)
    return candidate


class B64FileItem(BaseModel):
    name: str
    content_b64: str
    size: int = 0
    type: str = ""


class B64WorkspaceUploadReq(BaseModel):
    files: List[B64FileItem]
    mode: str = "merge"
    flat: bool = False


class B64ChatUploadReq(BaseModel):
    files: List[B64FileItem]


def process_workspace_upload_items(
    raw_items: List[Tuple[str, bytes]],
    mode: str = "merge",
    flat: bool = False,
) -> Dict[str, Any]:
    ensure_workspace(seed_if_empty=False)
    if mode == "replace":
        shutil.rmtree(WORKSPACE_DIR)
        UNDO_HISTORY.clear()
        WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

    imported: List[str] = []
    skipped: List[Dict[str, str]] = []
    used_flat_names = {p.name for p in WORKSPACE_DIR.iterdir() if p.is_file()} if flat else set()

    for raw_name, data in raw_items:
        clean_raw = (raw_name or "uploaded.py").replace("\\", "/").lstrip("/")
        if clean_raw.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as zf:
                    infos = zf.infolist()
                    if len(infos) > MAX_ZIP_FILES * 2:
                        raise HTTPException(status_code=400, detail="File ZIP có quá nhiều mục (>600).")
                    prefix = strip_common_zip_prefix([i.filename for i in infos])
                    total_extracted = 0
                    count_extracted = 0
                    for info in infos:
                        if info.is_dir():
                            continue
                        member = info.filename.replace("\\", "/")
                        if is_skipped_path(member):
                            continue
                        if prefix and member.startswith(prefix):
                            member = member[len(prefix):]
                        member = member.lstrip("/")
                        if not member or ".." in member.split("/"):
                            skipped.append({"name": info.filename, "reason": "Đường dẫn không an toàn"})
                            continue
                        if not is_allowed_filename(member):
                            skipped.append({"name": member, "reason": "Không phải Python/cấu hình hỗ trợ"})
                            continue
                        if info.file_size > MAX_SINGLE_FILE_BYTES:
                            skipped.append({"name": member, "reason": "File quá lớn (>5MB)"})
                            continue
                        total_extracted += info.file_size
                        count_extracted += 1
                        if total_extracted > MAX_ZIP_TOTAL_BYTES or count_extracted > MAX_ZIP_FILES:
                            skipped.append({"name": member, "reason": "Vượt giới hạn kích thước/số file ZIP"})
                            break
                        out_rel = flatten_unique_name(member, used_flat_names) if flat else member
                        norm, target = safe_resolve(out_rel)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            content_bytes = zf.read(info)
                        except RuntimeError as exc:
                            skipped.append({"name": member, "reason": f"Không giải nén được: {exc}"})
                            continue
                        target.write_bytes(content_bytes)
                        imported.append(norm)
            except zipfile.BadZipFile:
                skipped.append({"name": clean_raw, "reason": "File ZIP bị lỗi hoặc không hợp lệ"})
        else:
            candidate_name = Path(clean_raw).name if "/" not in clean_raw else clean_raw
            if not is_allowed_filename(candidate_name):
                skipped.append({"name": candidate_name, "reason": "Chỉ hỗ trợ Python & file cấu hình đi kèm"})
                continue
            if len(data) > MAX_SINGLE_FILE_BYTES:
                skipped.append({"name": candidate_name, "reason": "File vượt quá 5MB"})
                continue
            if ".." in candidate_name.split("/"):
                skipped.append({"name": candidate_name, "reason": "Đường dẫn không an toàn"})
                continue
            out_rel = flatten_unique_name(candidate_name, used_flat_names) if flat else candidate_name
            norm, target = safe_resolve(out_rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            imported.append(norm)

    return {
        "ok": True,
        "imported": imported,
        "skipped": skipped,
        "files": list_workspace_files(),
    }


def process_chat_inspect_items(raw_items: List[Tuple[str, bytes]]) -> Dict[str, Any]:
    results = []
    for raw_name, data in raw_items:
        raw_name = (raw_name or "file").replace("\\", "/")
        lower = raw_name.lower()

        if lower.endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as zf:
                    infos = zf.infolist()
                    prefix = strip_common_zip_prefix([i.filename for i in infos])
                    extracted_files: List[Dict[str, Any]] = []
                    skipped_files: List[str] = []
                    total_bytes = 0
                    for info in infos:
                        if info.is_dir():
                            continue
                        member = info.filename.replace("\\", "/")
                        if is_skipped_path(member):
                            continue
                        if prefix and member.startswith(prefix):
                            member = member[len(prefix):]
                        member = member.lstrip("/")
                        if not member or ".." in member.split("/"):
                            continue
                        if not is_allowed_filename(member) or is_image_file(member):
                            skipped_files.append(member)
                            continue
                        if info.file_size > MAX_SINGLE_FILE_BYTES or total_bytes + info.file_size > MAX_ZIP_TOTAL_BYTES:
                            skipped_files.append(f"{member} (quá lớn)")
                            continue
                        if len(extracted_files) >= MAX_ZIP_FILES:
                            skipped_files.append(f"{member} (vượt giới hạn)")
                            continue
                        try:
                            raw_bytes = zf.read(info)
                        except RuntimeError:
                            skipped_files.append(f"{member} (mã hóa/lỗi)")
                            continue
                        total_bytes += len(raw_bytes)
                        text = decode_text_safe(raw_bytes)
                        syntax = check_python_syntax(text, member) if is_python_file(member) else {"ok": True, "error": None, "line": None}
                        extracted_files.append({
                            "path": member,
                            "content": text,
                            "size": len(raw_bytes),
                            "lines": text.count("\n") + (1 if text else 0),
                            "is_python": is_python_file(member),
                            "syntax_ok": syntax["ok"],
                            "syntax_error": f"Dòng {syntax['line']}: {syntax['error']}" if not syntax["ok"] else None,
                        })
                    att_id = store_chat_attachment({
                        "kind": "zip",
                        "name": Path(raw_name).name,
                        "size": len(data),
                        "files": extracted_files,
                        "skipped": skipped_files[:30],
                    })
                    results.append({
                        "id": att_id,
                        "kind": "zip",
                        "name": Path(raw_name).name,
                        "size": len(data),
                        "file_count": len(extracted_files),
                        "python_count": sum(1 for f in extracted_files if f["is_python"]),
                        "error_count": sum(1 for f in extracted_files if not f["syntax_ok"]),
                        "skipped_count": len(skipped_files),
                        "file_list": [
                            {
                                "path": f["path"],
                                "lines": f["lines"],
                                "is_python": f["is_python"],
                                "syntax_ok": f["syntax_ok"],
                                "syntax_error": f["syntax_error"],
                            }
                            for f in extracted_files
                        ],
                    })
            except zipfile.BadZipFile:
                raise HTTPException(status_code=400, detail=f"File ZIP '{raw_name}' không hợp lệ hoặc bị hỏng.")

        elif is_image_file(lower):
            if len(data) > 6 * 1024 * 1024:
                raise HTTPException(status_code=400, detail=f"Ảnh '{raw_name}' quá lớn (>6MB).")
            mime = {
                ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".webp": "image/webp", ".gif": "image/gif",
            }.get(Path(lower).suffix, "image/png")
            data_url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
            att_id = store_chat_attachment({
                "kind": "image",
                "name": Path(raw_name).name,
                "size": len(data),
                "data_url": data_url,
            })
            results.append({
                "id": att_id,
                "kind": "image",
                "name": Path(raw_name).name,
                "size": len(data),
                "data_url": data_url,
            })

        elif is_allowed_filename(raw_name):
            if len(data) > MAX_SINGLE_FILE_BYTES:
                raise HTTPException(status_code=400, detail=f"File '{raw_name}' vượt quá 5MB.")
            text = decode_text_safe(data)
            syntax = check_python_syntax(text, raw_name) if is_python_file(raw_name) else {"ok": True, "error": None, "line": None}
            att_id = store_chat_attachment({
                "kind": "file",
                "name": Path(raw_name).name,
                "size": len(data),
                "content": text,
                "lines": text.count("\n") + (1 if text else 0),
                "is_python": is_python_file(raw_name),
                "syntax_ok": syntax["ok"],
                "syntax_error": f"Dòng {syntax['line']}: {syntax['error']}" if not syntax["ok"] else None,
            })
            results.append({
                "id": att_id,
                "kind": "file",
                "name": Path(raw_name).name,
                "size": len(data),
                "lines": text.count("\n") + (1 if text else 0),
                "is_python": is_python_file(raw_name),
                "syntax_ok": syntax["ok"],
                "syntax_error": f"Dòng {syntax['line']}: {syntax['error']}" if not syntax["ok"] else None,
            })
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Không hỗ trợ định dạng '{Path(raw_name).suffix}'. HuyDaiXuCoderPython chỉ hỗ trợ Python (.py), .zip, ảnh lỗi và file cấu hình text.",
            )

    return {"ok": True, "attachments": results}


def decode_b64_items(items: List[B64FileItem]) -> List[Tuple[str, bytes]]:
    decoded: List[Tuple[str, bytes]] = []
    for it in items:
        try:
            raw_b64 = (it.content_b64 or "").strip()
            if "," in raw_b64 and raw_b64.startswith("data:"):
                raw_b64 = raw_b64.split(",", 1)[1]
            data = base64.b64decode(raw_b64, validate=False)
            decoded.append((it.name, data))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Dữ liệu Base64 không hợp lệ cho '{it.name}': {exc}")
    return decoded


@app.post("/api/upload-b64")
async def api_upload_to_workspace_b64(req: B64WorkspaceUploadReq):
    """WAF/Cloudflare-safe Base64 JSON upload endpoint (fixes HTTP 403 on multipart .py/.zip uploads)."""
    if not req.files:
        raise HTTPException(status_code=400, detail="Không có file nào để tải lên.")
    raw_items = decode_b64_items(req.files)
    return process_workspace_upload_items(raw_items, mode=req.mode, flat=req.flat)


@app.post("/api/inspect-upload-b64")
async def api_inspect_upload_for_chat_b64(req: B64ChatUploadReq):
    """WAF/Cloudflare-safe Base64 JSON upload endpoint for AI Chat attachments."""
    if not req.files:
        raise HTTPException(status_code=400, detail="Không có file nào để đính kèm.")
    raw_items = decode_b64_items(req.files)
    return process_chat_inspect_items(raw_items)


@app.post("/api/upload")
async def api_upload_to_workspace(
    files: List[UploadFile] = File(...),
    mode: str = Form("merge"),  # "merge" | "replace"
    flat: bool = Form(False),
):
    raw_items = [(up.filename or "uploaded.py", await up.read()) for up in files]
    return process_workspace_upload_items(raw_items, mode=mode, flat=flat)


@app.post("/api/inspect-upload")
async def api_inspect_upload_for_chat(files: List[UploadFile] = File(...)):
    """Read uploaded files or .zip archives solely for AI Chat context (with option to load into Workspace)."""
    raw_items = [(up.filename or "file", await up.read()) for up in files]
    return process_chat_inspect_items(raw_items)


class LoadAttachmentReq(BaseModel):
    mode: str = "merge"  # "merge" | "replace"
    flat: bool = False


@app.post("/api/inspect-upload/{att_id}/load")
async def api_load_chat_attachment_to_workspace(att_id: str, req: LoadAttachmentReq):
    att = CHAT_ATTACHMENTS.get(att_id)
    if not att:
        raise HTTPException(status_code=404, detail="Tệp đính kèm đã hết hạn, vui lòng tải lên lại.")
    if att["kind"] == "image":
        raise HTTPException(status_code=400, detail="Không thể nhập file ảnh làm code Python.")

    ensure_workspace(seed_if_empty=False)
    if req.mode == "replace":
        shutil.rmtree(WORKSPACE_DIR)
        UNDO_HISTORY.clear()
        WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

    used_flat = {p.name for p in WORKSPACE_DIR.iterdir() if p.is_file()} if req.flat else set()
    imported: List[str] = []

    if att["kind"] == "zip":
        for f in att["files"]:
            rel = flatten_unique_name(f["path"], used_flat) if req.flat else f["path"]
            norm, target = safe_resolve(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f["content"], encoding="utf-8")
            imported.append(norm)
    elif att["kind"] == "file":
        rel = flatten_unique_name(att["name"], used_flat) if req.flat else att["name"]
        norm, target = safe_resolve(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(att["content"], encoding="utf-8")
        imported.append(norm)

    return {"ok": True, "imported": imported, "files": list_workspace_files()}


@app.get("/api/workspace/download")
async def api_download_workspace_zip():
    ensure_workspace()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in list_workspace_files():
            p = WORKSPACE_DIR / f["path"]
            zf.write(p, arcname=f["path"])
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="HuyDaiXuCoderPython_workspace.zip"'},
    )


# ============================================================
# PYTHON EXECUTION, PREVIEW & TERMINAL
# ============================================================
def is_python_web_app(code: str) -> bool:
    """Detect Flask/FastAPI/Starlette/Quart/Bottle web servers that would block forever if run directly."""
    indicators = (
        "Flask(", "FastAPI(", "Starlette(", "Quart(", "Bottle(",
        "uvicorn.run(", ".run(", "HTTPServer(", "make_server(",
    )
    has_framework = any(k in code for k in ("Flask(", "FastAPI(", "Starlette(", "Quart(", "Bottle(", "uvicorn.run("))
    has_server = any(k in code for k in ("app.run(", "uvicorn.run(", "serve(", "HTTPServer(", "make_server(", "socketio.run("))
    return has_framework or has_server


def inline_html_assets(html: str, base_dir: Path) -> str:
    """Inline sibling local CSS/JS assets so multi-file HTML projects preview cleanly inside srcdoc iframe."""
    def repl_css(m: re.Match) -> str:
        href = (m.group(1) or "").strip()
        if not href or href.startswith(("http://", "https://", "//", "data:")):
            return m.group(0)
        cand = (base_dir / href.lstrip("/")).resolve()
        try:
            cand.relative_to(WORKSPACE_DIR)
            if cand.exists() and cand.is_file() and cand.stat().st_size < 512 * 1024:
                css_txt = cand.read_text(encoding="utf-8", errors="replace")
                return f"<style>/* {href} */\n{css_txt}\n</style>"
        except Exception:
            pass
        return m.group(0)

    def repl_js(m: re.Match) -> str:
        src = (m.group(1) or "").strip()
        if not src or src.startswith(("http://", "https://", "//", "data:")):
            return m.group(0)
        cand = (base_dir / src.lstrip("/")).resolve()
        try:
            cand.relative_to(WORKSPACE_DIR)
            if cand.exists() and cand.is_file() and cand.stat().st_size < 512 * 1024:
                js_txt = cand.read_text(encoding="utf-8", errors="replace")
                return f"<script>/* {src} */\n{js_txt}\n</script>"
        except Exception:
            pass
        return m.group(0)

    html = re.sub(r'<link[^>]+rel=["\']stylesheet["\'][^>]*href=["\']([^"\']+)["\'][^>]*>', repl_css, html, flags=re.IGNORECASE)
    html = re.sub(r'<link[^>]+href=["\']([^"\']+)["\'][^>]*rel=["\']stylesheet["\'][^>]*>', repl_css, html, flags=re.IGNORECASE)
    html = re.sub(r'<script[^>]+src=["\']([^"\']+)["\'][^>]*>\s*</script>', repl_js, html, flags=re.IGNORECASE)
    return html


def probe_python_web_app(target: Path, route: str = "/", timeout: int = 10) -> Dict[str, Any]:
    """Safely load Flask/FastAPI/Starlette app without blocking on .run() and fetch route + discover all GET routes."""
    if not route.startswith("/"):
        route = "/" + route
    probe_code = f"""
import importlib.util, json, sys, traceback
sys.path.insert(0, {repr(str(WORKSPACE_DIR))})
sys.path.insert(0, {repr(str(target.parent))})

# Prevent blocking server calls at import time
def _noop(*a, **kw):
    return None

try:
    import uvicorn
    uvicorn.run = _noop
except Exception:
    pass

try:
    import flask
    flask.Flask.run = _noop
except Exception:
    pass

out = {{"ok": False, "framework": "unknown", "routes": [], "route": {repr(route)}, "status": 0, "content_type": "", "body": "", "error": ""}}
try:
    spec = importlib.util.spec_from_file_location("_live_preview_mod", {repr(str(target))})
    mod = importlib.util.module_from_spec(spec)
    mod.__name__ = "_live_preview_mod"
    spec.loader.exec_module(mod)
    app_obj = getattr(mod, "app", None) or getattr(mod, "application", None)
    if app_obj is None:
        for _k, _v in vars(mod).items():
            if hasattr(_v, "test_client") or (hasattr(_v, "routes") and hasattr(_v, "router")):
                app_obj = _v
                break
    if app_obj is None:
        out["error"] = "Không tìm thấy biến `app` (Flask/FastAPI) trong file."
    elif hasattr(app_obj, "test_client"):
        out["framework"] = "Flask"
        routes = []
        if hasattr(app_obj, "url_map"):
            for rule in app_obj.url_map.iter_rules():
                methods = rule.methods or set()
                if "GET" in methods and "<" not in rule.rule and not rule.rule.startswith("/static"):
                    routes.append(rule.rule)
        out["routes"] = sorted(set(routes))[:40]
        target_route = out["route"]
        client = app_obj.test_client()
        resp = client.get(target_route)
        if resp.status_code == 404 and target_route == "/" and out["routes"]:
            target_route = out["routes"][0]
            resp = client.get(target_route)
        out["route"] = target_route
        out["status"] = resp.status_code
        out["content_type"] = resp.headers.get("Content-Type", "")
        out["body"] = resp.get_data(as_text=True)[:120000]
        out["ok"] = True
    else:
        out["framework"] = "FastAPI/ASGI"
        routes = []
        for r in getattr(app_obj, "routes", []):
            p = getattr(r, "path", "")
            m = getattr(r, "methods", set()) or set()
            if p and "GET" in m and "{{" not in p and p not in ("/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"):
                routes.append(p)
        out["routes"] = sorted(set(routes))[:40]
        from starlette.testclient import TestClient
        client = TestClient(app_obj)
        target_route = out["route"]
        resp = client.get(target_route)
        if resp.status_code == 404 and target_route == "/" and out["routes"]:
            target_route = out["routes"][0]
            resp = client.get(target_route)
        out["route"] = target_route
        out["status"] = resp.status_code
        out["content_type"] = resp.headers.get("content-type", "")
        out["body"] = resp.text[:120000]
        out["ok"] = True
except Exception as exc:
    out["error"] = f"{{type(exc).__name__}}: {{exc}}\\n{{traceback.format_exc()[-1200:]}}"

print("__LIVE_PROBE_JSON__" + json.dumps(out, ensure_ascii=False))
"""
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(WORKSPACE_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
        )
        duration_ms = int((time.perf_counter() - t0) * 1000)
        marker = "__LIVE_PROBE_JSON__"
        if marker in proc.stdout:
            json_part = proc.stdout.split(marker, 1)[1].strip().splitlines()[0]
            data = json.loads(json_part)
            data["duration_ms"] = duration_ms
            return data
        return {
            "ok": False,
            "framework": "unknown",
            "routes": [],
            "route": route,
            "status": 0,
            "content_type": "",
            "body": "",
            "duration_ms": duration_ms,
            "error": (proc.stderr or proc.stdout or "Probe thất bại").strip()[:2000],
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "framework": "unknown",
            "routes": [],
            "route": route,
            "status": 0,
            "content_type": "",
            "body": "",
            "duration_ms": int((time.perf_counter() - t0) * 1000),
            "error": f"Timeout: nạp app.py quá {timeout}s (kiểm tra code chạy blocking ở ngoài `if __name__ == '__main__':`).",
        }


def run_node_subprocess(target: Path, timeout: int = 10) -> Dict[str, Any]:
    node_bin = shutil.which("node")
    if not node_bin:
        return {
            "ok": False,
            "available": False,
            "stdout": "",
            "stderr": "Máy chủ hiện tại chưa cài Node.js runtime (Render Python environment). Bạn vẫn có thể xem/sửa code JS hoặc preview file HTML/JS trên trình duyệt.",
            "returncode": 127,
            "duration_ms": 0,
        }
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [node_bin, str(target)],
            cwd=str(WORKSPACE_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return {
            "ok": proc.returncode == 0,
            "available": True,
            "stdout": proc.stdout[:30000],
            "stderr": proc.stderr[:30000],
            "returncode": proc.returncode,
            "duration_ms": int((time.perf_counter() - t0) * 1000),
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "available": True,
            "stdout": "",
            "stderr": f"Timeout: Node.js script chạy quá {timeout} giây (server blocking).",
            "returncode": 124,
            "duration_ms": int((time.perf_counter() - t0) * 1000),
        }


class RunReq(BaseModel):
    path: str
    timeout: int = 12
    route: str = "/"
    raw: bool = False


@app.post("/api/run")
async def api_run_python(req: RunReq):
    ensure_workspace()
    norm, target = safe_resolve(req.path)
    if not target.exists():
        return {"ok": False, "stdout": "", "stderr": f"Không tìm thấy file: {norm}", "returncode": 1, "duration_ms": 0, "path": norm}

    if target.suffix.lower() in (".js", ".mjs", ".cjs"):
        res = run_node_subprocess(target, timeout=min(15, max(2, req.timeout)))
        pv = detect_preview_content(res["stdout"], res["stderr"])
        return {**res, "path": norm, "preview": pv}

    if is_python_file(norm) and not req.raw:
        src = target.read_text(encoding="utf-8", errors="replace")
        if is_python_web_app(src):
            probe = probe_python_web_app(target, route=req.route or "/", timeout=10)
            if probe.get("ok"):
                routes_str = ", ".join(probe.get("routes") or [probe["route"]])
                stdout = (
                    f"[LIVE PREVIEW — {probe['framework']}] Không block server!\n"
                    f"GET {probe['route']} → HTTP {probe['status']} ({probe['duration_ms']}ms)\n"
                    f"Routes tìm thấy: {routes_str}\n"
                    f"{'-' * 50}\n"
                    f"{(probe['body'] or '')[:1500]}"
                )
                pv = detect_preview_content(probe["body"], "")
                return {
                    "ok": probe["status"] < 500,
                    "stdout": stdout,
                    "stderr": "",
                    "returncode": 0,
                    "duration_ms": probe["duration_ms"],
                    "path": norm,
                    "is_web_app": True,
                    "routes": probe.get("routes") or [],
                    "active_route": probe["route"],
                    "preview": {**pv, "routes": probe.get("routes") or [], "active_route": probe["route"], "framework": probe["framework"], "status": probe["status"]},
                }

    timeout = max(2, min(20, req.timeout))
    res = safe_run_python_subprocess(norm, timeout=timeout)
    preview = detect_preview_content(res["stdout"], res["stderr"])
    return {**res, "path": norm, "preview": preview}


class PreviewReq(BaseModel):
    path: str
    route: str = "/"


@app.post("/api/preview")
async def api_preview_file(req: PreviewReq):
    ensure_workspace()
    norm, target = safe_resolve(req.path)
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy file '{norm}'.")
    ext = target.suffix.lower()

    if is_image_file(norm) or ext == ".svg":
        if ext == ".svg":
            svg_txt = target.read_text(encoding="utf-8", errors="replace")
            return {"kind": "html", "path": norm, "ok": True, "content": f"<!DOCTYPE html><html><body style='margin:0;display:flex;align-items:center;justify-content:center;min-height:100vh;background:#070b14'>{svg_txt}</body></html>"}
        mime = {
            ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp", ".gif": "image/gif",
        }.get(ext, "image/png")
        b64 = base64.b64encode(target.read_bytes()).decode("ascii")
        return {"kind": "image", "path": norm, "content": f"data:{mime};base64,{b64}", "ok": True}

    content = target.read_text(encoding="utf-8", errors="replace")

    if ext in (".html", ".htm"):
        inlined = inline_html_assets(content, target.parent)
        return {"kind": "html", "path": norm, "content": inlined, "ok": True, "note": "HTML Live Preview (đã gộp CSS/JS nội bộ)"}

    if ext == ".md":
        return {"kind": "markdown", "path": norm, "content": content, "ok": True}

    if ext == ".json":
        try:
            pretty = json.dumps(json.loads(content), ensure_ascii=False, indent=2)
            return {"kind": "json", "path": norm, "content": pretty, "ok": True}
        except Exception as exc:
            return {"kind": "text", "path": norm, "content": f"JSON lỗi: {exc}\n\n{content}", "ok": False}

    if ext in (".js", ".mjs", ".cjs"):
        res = run_node_subprocess(target, timeout=10)
        if res["available"]:
            pv = detect_preview_content(res["stdout"], res["stderr"])
            return {
                "kind": pv["kind"] if res["ok"] or res["stdout"].strip() else "error",
                "path": norm,
                "ok": res["ok"],
                "content": pv["content"] if res["ok"] or res["stdout"].strip() else (res["stderr"] or "(Không có output)"),
                "duration_ms": res["duration_ms"],
                "note": "Node.js Output",
            }
        # Fallback: browser preview if JS is frontend code or show notice
        if any(k in content for k in ("document.", "window.", "console.log")):
            wrapped = f"""<!DOCTYPE html><html><head><meta charset='utf-8'></head><body style='background:#070b14;color:#67e8f9;font-family:monospace;padding:16px'><h3>Browser JS Preview — {norm}</h3><pre id='log'></pre><script>const _l=document.getElementById('log');const _orig=console.log;console.log=(...a)=>{{_l.textContent+=a.map(x=>typeof x==='object'?JSON.stringify(x,null,2):String(x)).join(' ')+'\n';_orig(...a);}};try{{{content}}}catch(e){{_l.style.color='#fda4af';_l.textContent+='ERROR: '+e.message;}}</script></body></html>"""
            return {"kind": "html", "path": norm, "ok": True, "content": wrapped, "note": "Chạy JS trong Browser Sandbox (máy chủ không có Node)"}
        return {"kind": "error", "path": norm, "ok": False, "content": res["stderr"]}

    if is_python_file(norm):
        chk = check_python_syntax(content, norm)
        if not chk["ok"]:
            return {
                "kind": "error",
                "path": norm,
                "ok": False,
                "content": f"SyntaxError tại dòng {chk['line']}: {chk['error']}\n{chk.get('text', '')}",
            }
        if is_python_web_app(content):
            probe = probe_python_web_app(target, route=req.route or "/", timeout=10)
            if probe.get("ok"):
                body = probe.get("body") or ""
                ctype = (probe.get("content_type") or "").lower()
                if "html" in ctype or "<html" in body.lower() or "<!doctype html" in body.lower():
                    kind = "html"
                    out_content = inline_html_assets(body, target.parent)
                elif "json" in ctype or (body.strip().startswith(("{", "[")) and body.strip().endswith(("}", "]"))):
                    try:
                        out_content = json.dumps(json.loads(body), ensure_ascii=False, indent=2)
                        kind = "json"
                    except Exception:
                        out_content = body
                        kind = "text"
                else:
                    out_content = body or "(Response rỗng)"
                    kind = "text"
                return {
                    "kind": kind,
                    "path": norm,
                    "ok": probe["status"] < 500,
                    "content": out_content,
                    "raw_stdout": body,
                    "routes": probe.get("routes") or [],
                    "active_route": probe["route"],
                    "status_code": probe["status"],
                    "framework": probe["framework"],
                    "duration_ms": probe["duration_ms"],
                    "note": f"{probe['framework']} • GET {probe['route']} ({probe['status']})",
                }
            else:
                return {
                    "kind": "error",
                    "path": norm,
                    "ok": False,
                    "content": probe.get("error") or "Không thể preview web app Python.",
                    "duration_ms": probe.get("duration_ms", 0),
                    "note": "Lỗi khởi nạp web app",
                }

        res = safe_run_python_subprocess(norm, timeout=10)
        pv = detect_preview_content(res["stdout"], res["stderr"])
        return {
            "kind": pv["kind"] if res["ok"] or res["stdout"].strip() else "error",
            "path": norm,
            "ok": res["ok"],
            "content": pv["content"] if res["ok"] or res["stdout"].strip() else (res["stderr"] or "(Không có output)"),
            "raw_stdout": res["stdout"],
            "stderr": res["stderr"],
            "returncode": res["returncode"],
            "duration_ms": res["duration_ms"],
        }

    return {"kind": "text", "path": norm, "content": content, "ok": True}


SAFE_PIP_PKG_RE = re.compile(r"^[A-Za-z0-9._\-\[\]=<>!~,@/]+$")


def append_packages_to_requirements(packages: List[str]) -> List[str]:
    """Append newly installed packages to workspace requirements.txt (avoiding duplicates)."""
    ensure_workspace()
    req_file = WORKSPACE_DIR / "requirements.txt"
    existing_text = req_file.read_text(encoding="utf-8", errors="replace") if req_file.exists() else ""
    existing_bases = set()
    for line in existing_text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        base = re.split(r"[=<>!~\[@\s]", s, maxsplit=1)[0].lower().replace("_", "-")
        if base:
            existing_bases.add(base)
    added: List[str] = []
    for pkg in packages:
        if pkg.startswith("-"):
            continue
        base = re.split(r"[=<>!~\[@\s]", pkg, maxsplit=1)[0].lower().replace("_", "-")
        if base and base not in existing_bases:
            existing_bases.add(base)
            added.append(pkg)
    if added:
        prefix = "" if (not existing_text or existing_text.endswith("\n")) else "\n"
        req_file.write_text(existing_text + prefix + "\n".join(added) + "\n", encoding="utf-8")
    return added


def run_pip_command(
    pip_args: List[str],
    save_packages: Optional[List[str]] = None,
    from_requirements: bool = False,
    timeout: int = 90,
) -> Dict[str, Any]:
    ensure_workspace()
    cleaned_args: List[str] = []
    if from_requirements and len(pip_args) == 3 and pip_args[1] == "-r":
        norm, target = safe_resolve(pip_args[2])
        if not target.exists():
            return {"ok": False, "lines": [{"type": "err", "text": f"Không tìm thấy {norm}"}], "stdout": "", "stderr": f"Không tìm thấy {norm}", "returncode": 1}
        cleaned_args = ["install", "--no-input", "--disable-pip-version-check", "-r", str(target)]
    else:
        for a in pip_args:
            if a in ("--upgrade", "-U", "--no-cache-dir", "-y", "--yes", "install", "uninstall", "list", "freeze", "show", "--version", "-v"):
                cleaned_args.append(a)
            elif SAFE_PIP_PKG_RE.match(a):
                cleaned_args.append(a)
            else:
                return {"ok": False, "lines": [{"type": "err", "text": f"Tên gói không hợp lệ: {a}"}], "stdout": "", "stderr": f"Tên gói không hợp lệ: {a}", "returncode": 1}
        if cleaned_args and cleaned_args[0] == "install":
            cleaned_args.insert(1, "--disable-pip-version-check")
            cleaned_args.insert(1, "--no-input")

    try:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        proc = subprocess.run(
            [sys.executable, "-m", "pip"] + cleaned_args,
            cwd=str(WORKSPACE_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
        )
        lines: List[Dict[str, str]] = []
        out_lines = (proc.stdout or "").splitlines()
        err_lines = (proc.stderr or "").splitlines()
        for l in out_lines[-80:]:
            lines.append({"type": "ok" if proc.returncode == 0 else "sys", "text": l})
        for l in err_lines[-40:]:
            lines.append({"type": "err" if proc.returncode != 0 else "warn", "text": l})
        added_reqs: List[str] = []
        if proc.returncode == 0 and save_packages:
            added_reqs = append_packages_to_requirements(save_packages)
            if added_reqs:
                lines.append({"type": "ok", "text": f"✓ Đã tự ghi vào requirements.txt: {', '.join(added_reqs)}"})
        if not lines:
            lines.append({"type": "ok" if proc.returncode == 0 else "err", "text": f"pip exit={proc.returncode}"})
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-4000:],
            "stderr": proc.stderr[-4000:],
            "added_to_requirements": added_reqs,
            "lines": lines,
        }
    except subprocess.TimeoutExpired:
        msg = f"Timeout: pip chạy quá {timeout} giây."
        return {"ok": False, "returncode": 124, "stdout": "", "stderr": msg, "added_to_requirements": [], "lines": [{"type": "err", "text": msg}]}
    except Exception as exc:
        return {"ok": False, "returncode": 1, "stdout": "", "stderr": str(exc), "added_to_requirements": [], "lines": [{"type": "err", "text": str(exc)}]}


class PipInstallReq(BaseModel):
    packages: List[str]
    upgrade: bool = False


@app.post("/api/pip/install")
async def api_pip_install(req: PipInstallReq):
    pkgs = [p.strip() for p in req.packages if p.strip()]
    if not pkgs:
        raise HTTPException(status_code=400, detail="Chưa nhập tên thư viện cần cài.")
    args = ["install"] + (["--upgrade"] if req.upgrade else []) + pkgs
    res = run_pip_command(args, save_packages=pkgs, timeout=90)
    return {**res, "files": list_workspace_files()}


class TerminalReq(BaseModel):
    command: str


@app.post("/api/terminal")
async def api_terminal(req: TerminalReq):
    ensure_workspace()
    raw = (req.command or "").strip()
    if not raw:
        return {"lines": []}

    parts = raw.split()
    cmd = parts[0].lower()

    if cmd == "help":
        return {
            "lines": [
                {"type": "sys", "text": "Lệnh hỗ trợ (Python Workspace):"},
                {"type": "ok", "text": "  ls / tree                - Liệt kê file trong workspace"},
                {"type": "ok", "text": "  cat <file>               - Xem nội dung file kèm số dòng"},
                {"type": "ok", "text": "  check <file.py>          - Kiểm tra cú pháp Python (ast.parse)"},
                {"type": "ok", "text": "  python <file.py>         - Chạy file Python thật"},
                {"type": "ok", "text": "  python -c \"<code>\"       - Chạy nhanh đoạn code Python"},
                {"type": "ok", "text": "  grep <từ_khóa>           - Tìm chuỗi trong các file Python"},
                {"type": "ok", "text": "  touch <file.py>          - Tạo file mới"},
                {"type": "ok", "text": "  rm <file>                - Xóa file"},
                {"type": "ok", "text": "  pip install <pkg>        - Cài thư viện Python & tự thêm vào requirements.txt"},
                {"type": "ok", "text": "  pip uninstall <pkg>      - Gỡ thư viện Python"},
                {"type": "ok", "text": "  pip list / freeze        - Xem thư viện Python đã cài"},
                {"type": "ok", "text": "  status / whoami / clear  - Trạng thái hệ thống"},
            ]
        }

    if cmd in ("ls", "dir", "tree"):
        files = list_workspace_files()
        if not files:
            return {"lines": [{"type": "warn", "text": "(workspace rỗng)"}]}
        return {
            "lines": [
                {
                    "type": "ok" if f["syntax_ok"] else "err",
                    "text": f"{'🐍' if f['is_python'] else '📄'} {f['path']:<28} {f['lines']:>4} dòng   {f['size']:>6} B"
                    + (f"   [LỖI: {f['syntax_error']}]" if not f["syntax_ok"] else ""),
                }
                for f in files
            ]
        }

    if cmd == "pwd":
        return {"lines": [{"type": "sys", "text": "/workspace (HuyDaiXuCoderPython)"}]}

    if cmd == "whoami":
        return {"lines": [{"type": "ok", "text": "huydaixu (Python IDE Workspace)"}]}

    if cmd == "status":
        files = list_workspace_files()
        py_cnt = sum(1 for f in files if f["is_python"])
        return {
            "lines": [
                {
                    "type": "ok",
                    "text": f"Online | Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} | {len(files)} file ({py_cnt} file .py) | Model: {DEFAULT_MODEL}",
                }
            ]
        }

    if cmd == "cat" and len(parts) >= 2:
        try:
            norm, target = safe_resolve(parts[1])
            if not target.exists():
                return {"lines": [{"type": "err", "text": f"cat: {parts[1]}: Không tìm thấy file"}]}
            txt = target.read_text(encoding="utf-8", errors="replace")
            formatted, _, _, total = add_line_numbers(txt, 1, 120)
            lines = [{"type": "sys", "text": f"--- {norm} ({total} dòng) ---"}]
            lines += [{"type": "sys", "text": l} for l in formatted.splitlines()]
            if total > 120:
                lines.append({"type": "warn", "text": f"... còn {total - 120} dòng nữa"})
            return {"lines": lines}
        except HTTPException as e:
            return {"lines": [{"type": "err", "text": e.detail}]}

    if cmd == "check":
        targets = [parts[1]] if len(parts) >= 2 else [f["path"] for f in list_workspace_files() if f["is_python"]]
        lines = []
        for t in targets:
            try:
                norm, target = safe_resolve(t)
                if not target.exists():
                    lines.append({"type": "err", "text": f"Không tìm thấy: {norm}"})
                    continue
                chk = check_python_syntax(target.read_text(encoding="utf-8", errors="replace"), norm)
                if chk["ok"]:
                    lines.append({"type": "ok", "text": f"✅ {norm}: Cú pháp Python hợp lệ"})
                else:
                    lines.append({"type": "err", "text": f"❌ {norm} (dòng {chk['line']}): {chk['error']}"})
            except HTTPException as e:
                lines.append({"type": "err", "text": e.detail})
        return {"lines": lines}

    if cmd == "grep" and len(parts) >= 2:
        query = " ".join(parts[1:]).strip("\"'")
        hits = []
        for f in list_workspace_files():
            if f["is_image"]:
                continue
            txt = (WORKSPACE_DIR / f["path"]).read_text(encoding="utf-8", errors="replace")
            for idx, line in enumerate(txt.splitlines(), start=1):
                if query.lower() in line.lower():
                    hits.append({"type": "sys", "text": f"{f['path']}:{idx}: {line.strip()[:120]}"})
                    if len(hits) >= 40:
                        break
            if len(hits) >= 40:
                break
        return {"lines": hits or [{"type": "warn", "text": f"Không tìm thấy '{query}'"}]}

    if cmd == "touch" and len(parts) >= 2:
        try:
            norm, target = safe_resolve(parts[1])
            if not is_allowed_filename(norm):
                return {"lines": [{"type": "err", "text": "Chỉ hỗ trợ file Python và cấu hình đi kèm."}]}
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_text("# File mới\n" if is_python_file(norm) else "", encoding="utf-8")
            return {"lines": [{"type": "ok", "text": f"Đã tạo {norm}"}], "refresh_files": True}
        except HTTPException as e:
            return {"lines": [{"type": "err", "text": e.detail}]}

    if cmd == "rm" and len(parts) >= 2:
        try:
            norm, target = safe_resolve(parts[1])
            if target.exists():
                target.unlink()
                UNDO_HISTORY.pop(norm, None)
                return {"lines": [{"type": "ok", "text": f"Đã xóa {norm}"}], "refresh_files": True}
            return {"lines": [{"type": "err", "text": f"Không tìm thấy: {norm}"}]}
        except HTTPException as e:
            return {"lines": [{"type": "err", "text": e.detail}]}

    if cmd in ("python", "python3", "run"):
        if len(parts) >= 3 and parts[1] == "-c":
            code_match = re.search(r"-c\s+(['\"])(.*)\1\s*$", raw, re.DOTALL)
            inline_code = code_match.group(2) if code_match else " ".join(parts[2:])
            try:
                env = os.environ.copy()
                env["PYTHONIOENCODING"] = "utf-8"
                proc = subprocess.run(
                    [sys.executable, "-c", inline_code],
                    cwd=str(WORKSPACE_DIR),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=10,
                    env=env,
                )
                lines = []
                if proc.stdout:
                    lines += [{"type": "ok", "text": l} for l in proc.stdout.splitlines()[:80]]
                if proc.stderr:
                    lines += [{"type": "err", "text": l} for l in proc.stderr.splitlines()[:80]]
                if not lines:
                    lines.append({"type": "sys", "text": "(exit 0, không có output)"})
                return {"lines": lines}
            except subprocess.TimeoutExpired:
                return {"lines": [{"type": "err", "text": "Timeout: chạy quá 10 giây."}]}
        elif len(parts) >= 2:
            raw_flag = "--raw" in parts[2:]
            norm_t, target_t = safe_resolve(parts[1])
            if target_t.exists() and is_python_file(norm_t) and not raw_flag:
                src_t = target_t.read_text(encoding="utf-8", errors="replace")
                if is_python_web_app(src_t):
                    probe = probe_python_web_app(target_t, route="/", timeout=10)
                    if probe.get("ok"):
                        routes_list = probe.get("routes") or [probe["route"]]
                        lines = [
                            {"type": "ok", "text": f"🚀 [{probe['framework']} LIVE] {norm_t} khởi nạp thành công ({probe['duration_ms']}ms) — không bị Timeout!"},
                            {"type": "ok", "text": f"   GET {probe['route']} → HTTP {probe['status']} ({probe.get('content_type','')})"},
                            {"type": "sys", "text": f"   Routes ({len(routes_list)}): {', '.join(routes_list[:15])}"},
                            {"type": "sys", "text": "   👉 Bấm nút 'Preview' để xem giao diện & chuyển route trực tiếp!"},
                        ]
                        body_preview = (probe.get("body") or "").strip().splitlines()[:20]
                        lines += [{"type": "ok", "text": f"   {l[:140]}"} for l in body_preview]
                        return {"lines": lines, "refresh_files": True, "open_preview": norm_t}
                    return {"lines": [{"type": "err", "text": f"❌ Lỗi nạp {norm_t}: {probe.get('error','')}"}]}
            res = safe_run_python_subprocess(parts[1], timeout=12)
            lines = [{"type": "sys", "text": f"[RUN] {parts[1]} ({res['duration_ms']}ms, exit={res['returncode']})"}]
            if res["stdout"]:
                lines += [{"type": "ok", "text": l} for l in res["stdout"].splitlines()[:120]]
            if res["stderr"]:
                lines += [{"type": "err", "text": l} for l in res["stderr"].splitlines()[:120]]
            return {"lines": lines, "refresh_files": True}
        else:
            return {"lines": [{"type": "sys", "text": f"Python {sys.version}"}]}

    if cmd in ("pip", "pip3") or (cmd in ("python", "python3") and len(parts) >= 3 and parts[1] == "-m" and parts[2] == "pip"):
        pip_args = parts[3:] if (cmd in ("python", "python3") and len(parts) >= 3 and parts[2] == "pip") else parts[1:]
        if not pip_args:
            return {"lines": [{"type": "sys", "text": "Dùng: pip install <tên_thư_viện>, pip install -r requirements.txt, pip uninstall <pkg>, pip list, pip show <pkg>, pip freeze"}]}
        sub = pip_args[0].lower()
        if sub == "install":
            rest = pip_args[1:]
            if not rest:
                return {"lines": [{"type": "warn", "text": "Ví dụ: pip install flask requests hoặc pip install -r requirements.txt"}]}
            if len(rest) >= 2 and rest[0] == "-r":
                res = run_pip_command(["install", "-r", rest[1]], from_requirements=True)
            else:
                res = run_pip_command(["install"] + rest, save_packages=rest)
            return {"lines": res["lines"], "refresh_files": True}
        if sub == "uninstall":
            pkgs = [p for p in pip_args[1:] if p not in ("-y", "--yes")]
            if not pkgs:
                return {"lines": [{"type": "warn", "text": "Ví dụ: pip uninstall flask"}]}
            res = run_pip_command(["uninstall", "-y"] + pkgs)
            return {"lines": res["lines"], "refresh_files": True}
        if sub in ("list", "freeze", "--version", "-v", "show"):
            res = run_pip_command(pip_args[:4], timeout=15)
            return {"lines": res["lines"]}
        return {"lines": [{"type": "err", "text": f"Lệnh pip '{sub}' không hỗ trợ. Dùng: install, uninstall, list, freeze, show."}]}

    if cmd in ("node", "nodejs") and len(parts) >= 2:
        try:
            norm_n, target_n = safe_resolve(parts[1])
            if not target_n.exists():
                return {"lines": [{"type": "err", "text": f"node: không tìm thấy {norm_n}"}]}
            res = run_node_subprocess(target_n, timeout=10)
            lines = [{"type": "sys", "text": f"[NODE] {norm_n} ({res['duration_ms']}ms, exit={res['returncode']})"}]
            if res["stdout"]:
                lines += [{"type": "ok", "text": l} for l in res["stdout"].splitlines()[:100]]
            if res["stderr"]:
                lines += [{"type": "err", "text": l} for l in res["stderr"].splitlines()[:100]]
            return {"lines": lines}
        except HTTPException as e:
            return {"lines": [{"type": "err", "text": e.detail}]}

    return {"lines": [{"type": "err", "text": f"Lệnh không hỗ trợ: '{cmd}'. Gõ 'help' để xem danh sách."}]}


# ============================================================
# AGENTIC AI TOOLS (SURGICAL FILE EDITING — MỞ FILE & VÁ DÒNG)
# ============================================================
AI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "Liệt kê tất cả file trong workspace Python hiện tại kèm số dòng và trạng thái cú pháp.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_in_files",
            "description": "Tìm chuỗi/tên hàm/lỗi trong toàn bộ file workspace để biết chính xác file và số dòng trước khi mở sửa.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Từ khóa cần tìm"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_file",
            "description": "Mở file để đọc nội dung kèm số dòng. BẮT BUỘC gọi công cụ này trước khi dùng edit_file_lines để sửa đúng dòng.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Đường dẫn tương đối của file trong workspace"},
                    "start_line": {"type": "integer", "description": "Dòng bắt đầu (mặc định 1)"},
                    "end_line": {"type": "integer", "description": "Dòng kết thúc (mặc định 300)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file_lines",
            "description": (
                "Vá/sửa CHỈ những dòng cần thay đổi trong file đã tồn tại (KHÔNG ghi lại toàn bộ file!). "
                "Ưu tiên truyền old_str (phải khớp duy nhất 1 vị trí, kèm 1-3 dòng ngữ cảnh nếu cần) và new_str."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File cần sửa (phải gọi open_file trước)"},
                    "summary": {"type": "string", "description": "Tóm tắt ngắn gọn thay đổi bằng tiếng Việt"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_str": {"type": "string", "description": "Đoạn code cũ chính xác cần thay (không kèm số dòng)"},
                                "new_str": {"type": "string", "description": "Đoạn code mới thay thế"},
                                "start_line": {"type": "integer", "description": "Tùy chọn: dòng bắt đầu nếu sửa theo phạm vi dòng"},
                                "end_line": {"type": "integer", "description": "Tùy chọn: dòng kết thúc nếu sửa theo phạm vi dòng"},
                                "new_content": {"type": "string", "description": "Tùy chọn: nội dung thay cho start_line..end_line"},
                            },
                        },
                        "description": "Danh sách các bản vá nhỏ",
                    },
                },
                "required": ["path", "edits"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": "Chỉ dùng để TẠO FILE MỚI chưa tồn tại. TUYỆT ĐỐI không dùng để ghi đè file đã có (hãy dùng open_file + edit_file_lines).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Tên file Python hoặc cấu hình mới"},
                    "content": {"type": "string", "description": "Nội dung ban đầu của file mới"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_python_syntax",
            "description": "Kiểm tra cú pháp Python của 1 file bằng ast.parse.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Chạy thử file Python để kiểm tra output hoặc xác minh bản sửa lỗi.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_file_outline",
            "description": "Xem nhanh cấu trúc AST (class, method, def, dòng bắt đầu/kết thúc) của 1 file Python lớn trước khi mở.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "workspace_diagnostics",
            "description": "Quét toàn bộ dự án Python tìm SyntaxError và cảnh báo lỗi tiềm ẩn (bare except, mutable default, eval/exec).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_attachment",
            "description": "Đọc đầy đủ 1 file cụ thể nằm bên trong file ZIP hoặc tệp đã đính kèm trong tin nhắn hiện tại.",
            "parameters": {
                "type": "object",
                "properties": {
                    "attachment_id": {"type": "string", "description": "ID tệp đính kèm (tùy chọn)"},
                    "path": {"type": "string", "description": "Đường dẫn file bên trong ZIP"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Xóa file không còn dùng trong workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pip_install",
            "description": "Cài đặt thư viện Python thiếu (ví dụ flask, requests, pandas, pillow...) bằng pip và tự động thêm vào requirements.txt.",
            "parameters": {
                "type": "object",
                "properties": {
                    "packages": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Danh sách tên gói cần cài, ví dụ ['flask', 'flask-cors']",
                    }
                },
                "required": ["packages"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rename_file",
            "description": "Đổi tên hoặc di chuyển file trong workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "old_path": {"type": "string"},
                    "new_path": {"type": "string"},
                },
                "required": ["old_path", "new_path"],
            },
        },
    },
]

READ_ONLY_TOOL_NAMES = {
    "list_files", "search_in_files", "open_file", "check_python_syntax",
    "get_file_outline", "workspace_diagnostics", "read_attachment",
}


def sse_event(event_type: str, payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps({'type': event_type, **payload}, ensure_ascii=False)}\n\n"


def execute_ai_tool(
    name: str,
    args: Dict[str, Any],
    review_mode: bool,
    opened_files: set,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Execute one AI tool and return (result_json_for_llm, ui_events_to_emit)."""
    ui_events: List[Dict[str, Any]] = []
    ensure_workspace()

    try:
        if name == "list_files":
            files = list_workspace_files()
            return json.dumps(
                [
                    {
                        "path": f["path"],
                        "lines": f["lines"],
                        "is_python": f["is_python"],
                        "syntax_ok": f["syntax_ok"],
                        "syntax_error": f["syntax_error"],
                    }
                    for f in files
                ],
                ensure_ascii=False,
            ), ui_events

        if name == "search_in_files":
            q = str(args.get("query", "")).strip()
            hits = []
            for f in list_workspace_files():
                if f["is_image"]:
                    continue
                txt = (WORKSPACE_DIR / f["path"]).read_text(encoding="utf-8", errors="replace")
                for idx, line in enumerate(txt.splitlines(), start=1):
                    if q.lower() in line.lower():
                        hits.append({"path": f["path"], "line": idx, "text": line[:180]})
                        if len(hits) >= 40:
                            break
                if len(hits) >= 40:
                    break
            return json.dumps({"query": q, "hits": hits}, ensure_ascii=False), ui_events

        if name == "open_file":
            norm, target = safe_resolve(str(args.get("path", "")))
            if not target.exists():
                return json.dumps({"ok": False, "error": f"Không tìm thấy file '{norm}'."}, ensure_ascii=False), ui_events
            if is_image_file(norm):
                return json.dumps({"ok": False, "error": f"'{norm}' là file ảnh."}, ensure_ascii=False), ui_events
            raw = target.read_text(encoding="utf-8", errors="replace")
            start = int(args.get("start_line") or 1)
            end = int(args.get("end_line") or 300)
            numbered, s, e, total = add_line_numbers(raw, start, end)
            opened_files.add(norm)
            ui_events.append({
                "event": "file_opened",
                "path": norm,
                "start_line": s,
                "end_line": e,
                "total_lines": total,
            })
            return json.dumps(
                {
                    "ok": True,
                    "path": norm,
                    "range": f"{s}-{e}",
                    "total_lines": total,
                    "content": numbered,
                    "note": "Hãy dùng edit_file_lines để sửa đúng dòng cần thiết (không ghi đè cả file).",
                },
                ensure_ascii=False,
            ), ui_events

        if name == "edit_file_lines":
            norm, target = safe_resolve(str(args.get("path", "")))
            if not target.exists():
                return json.dumps(
                    {"ok": False, "error": f"File '{norm}' chưa tồn tại. Dùng create_file để tạo mới."},
                    ensure_ascii=False,
                ), ui_events
            edits = args.get("edits") or []
            summary = str(args.get("summary") or "Cập nhật code Python")
            old_text = target.read_text(encoding="utf-8", errors="replace")
            new_text, err, applied = apply_surgical_edits(old_text, edits)
            if err:
                return json.dumps({"ok": False, "error": err}, ensure_ascii=False), ui_events

            diff_info = compute_diff_stats(old_text, new_text, norm)
            syntax = check_python_syntax(new_text, norm) if is_python_file(norm) else {"ok": True, "error": None, "line": None}

            if review_mode:
                ui_events.append({
                    "event": "staged_patch",
                    "path": norm,
                    "summary": summary,
                    "edits": edits,
                    "applied": applied,
                    "diff": diff_info["diff"],
                    "added": diff_info["added"],
                    "removed": diff_info["removed"],
                    "changed_lines": diff_info["changed_lines"],
                    "syntax": syntax,
                })
                return json.dumps(
                    {
                        "ok": True,
                        "status": "staged_for_review",
                        "path": norm,
                        "added": diff_info["added"],
                        "removed": diff_info["removed"],
                        "syntax": syntax,
                        "note": "Đã tạo bản vá Diff chờ người dùng bấm Chấp nhận (Review Mode).",
                    },
                    ensure_ascii=False,
                ), ui_events

            push_undo(norm, old_text)
            target.write_text(new_text, encoding="utf-8")
            ui_events.append({
                "event": "file_patched",
                "path": norm,
                "summary": summary,
                "applied": applied,
                "diff": diff_info["diff"],
                "added": diff_info["added"],
                "removed": diff_info["removed"],
                "changed_lines": diff_info["changed_lines"],
                "syntax": syntax,
                "content": new_text,
                "can_undo": True,
            })
            return json.dumps(
                {
                    "ok": True,
                    "status": "patched",
                    "path": norm,
                    "applied": applied,
                    "added": diff_info["added"],
                    "removed": diff_info["removed"],
                    "syntax": syntax,
                    "message": f"Đã vá {norm} (+{diff_info['added']} / -{diff_info['removed']} dòng).",
                },
                ensure_ascii=False,
            ), ui_events

        if name == "create_file":
            norm, target = safe_resolve(str(args.get("path", "")))
            if not is_allowed_filename(norm):
                return json.dumps(
                    {"ok": False, "error": f"Chỉ hỗ trợ file Python & cấu hình đi kèm. Không hỗ trợ '{Path(norm).suffix}'."},
                    ensure_ascii=False,
                ), ui_events
            if target.exists() and target.stat().st_size > 0:
                return json.dumps(
                    {
                        "ok": False,
                        "error": f"File '{norm}' ĐÃ TỒN TẠI! Không được ghi đè toàn bộ file. Hãy gọi open_file('{norm}') rồi edit_file_lines.",
                    },
                    ensure_ascii=False,
                ), ui_events
            content = str(args.get("content", ""))
            target.parent.mkdir(parents=True, exist_ok=True)
            if review_mode:
                ui_events.append({
                    "event": "staged_create",
                    "path": norm,
                    "content": content,
                    "lines": content.count("\n") + (1 if content else 0),
                })
                return json.dumps({"ok": True, "status": "staged_create", "path": norm}, ensure_ascii=False), ui_events
            target.write_text(content, encoding="utf-8")
            syntax = check_python_syntax(content, norm) if is_python_file(norm) else {"ok": True, "error": None, "line": None}
            ui_events.append({
                "event": "file_created",
                "path": norm,
                "content": content,
                "lines": content.count("\n") + (1 if content else 0),
                "syntax": syntax,
            })
            return json.dumps({"ok": True, "status": "created", "path": norm, "syntax": syntax}, ensure_ascii=False), ui_events

        if name == "check_python_syntax":
            norm, target = safe_resolve(str(args.get("path", "")))
            if not target.exists():
                return json.dumps({"ok": False, "error": f"Không tìm thấy '{norm}'"}, ensure_ascii=False), ui_events
            txt = target.read_text(encoding="utf-8", errors="replace")
            chk = check_python_syntax(txt, norm)
            warns = analyze_python_static(txt, norm) if chk["ok"] and is_python_file(norm) else []
            return json.dumps({"path": norm, **chk, "warnings": warns}, ensure_ascii=False), ui_events

        if name == "get_file_outline":
            norm, target = safe_resolve(str(args.get("path", "")))
            if not target.exists():
                return json.dumps({"ok": False, "error": f"Không tìm thấy '{norm}'"}, ensure_ascii=False), ui_events
            txt = target.read_text(encoding="utf-8", errors="replace")
            outline = extract_python_outline(txt) if is_python_file(norm) else []
            return json.dumps(
                {"ok": True, "path": norm, "lines": txt.count("\n") + 1, "outline": outline},
                ensure_ascii=False,
            ), ui_events

        if name == "workspace_diagnostics":
            report = []
            for f in list_workspace_files():
                if not f["is_python"]:
                    continue
                txt = (WORKSPACE_DIR / f["path"]).read_text(encoding="utf-8", errors="replace")
                chk = check_python_syntax(txt, f["path"])
                warns = analyze_python_static(txt, f["path"]) if chk["ok"] else []
                if not chk["ok"] or warns:
                    report.append({"path": f["path"], "syntax": chk, "warnings": warns})
            return json.dumps(
                {"ok": True, "total_issues_files": len(report), "issues": report},
                ensure_ascii=False,
            ), ui_events

        if name == "read_attachment":
            target_p = str(args.get("path", "")).strip().lstrip("/")
            att_id_req = str(args.get("attachment_id", "")).strip()
            s_ln = int(args.get("start_line") or 1)
            e_ln = int(args.get("end_line") or 400)
            candidates = [CHAT_ATTACHMENTS[att_id_req]] if att_id_req in CHAT_ATTACHMENTS else list(reversed(CHAT_ATTACHMENTS.values()))
            for att in candidates:
                if att.get("kind") == "file" and att.get("name") == target_p:
                    num, s, e, tot = add_line_numbers(att["content"], s_ln, e_ln)
                    return json.dumps({"ok": True, "path": target_p, "range": f"{s}-{e}/{tot}", "content": num}, ensure_ascii=False), ui_events
                if att.get("kind") == "zip":
                    for zf_item in att.get("files", []):
                        if zf_item["path"] == target_p or zf_item["path"].endswith("/" + target_p):
                            num, s, e, tot = add_line_numbers(zf_item["content"], s_ln, e_ln)
                            return json.dumps({"ok": True, "zip": att["name"], "path": zf_item["path"], "range": f"{s}-{e}/{tot}", "content": num}, ensure_ascii=False), ui_events
            return json.dumps({"ok": False, "error": f"Không tìm thấy '{target_p}' trong tệp đính kèm."}, ensure_ascii=False), ui_events

        if name == "delete_file":
            norm, target = safe_resolve(str(args.get("path", "")))
            if not target.exists():
                return json.dumps({"ok": False, "error": f"Không tìm thấy '{norm}'"}, ensure_ascii=False), ui_events
            target.unlink()
            UNDO_HISTORY.pop(norm, None)
            return json.dumps({"ok": True, "deleted": norm}, ensure_ascii=False), ui_events

        if name == "pip_install":
            pkgs = [str(p).strip() for p in (args.get("packages") or []) if str(p).strip()]
            if not pkgs:
                return json.dumps({"ok": False, "error": "Danh sách packages trống."}, ensure_ascii=False), ui_events
            res = run_pip_command(["install"] + pkgs, save_packages=pkgs, timeout=90)
            ui_events.append({"event": "pip_installed", "packages": pkgs, "ok": res["ok"], "added": res.get("added_to_requirements", [])})
            return json.dumps({"ok": res["ok"], "packages": pkgs, "added_to_requirements": res.get("added_to_requirements", []), "stdout": res["stdout"][-1200:], "stderr": res["stderr"][-1200:]}, ensure_ascii=False), ui_events

        if name == "rename_file":
            old_norm, old_target = safe_resolve(str(args.get("old_path", "")))
            new_norm, new_target = safe_resolve(str(args.get("new_path", "")))
            if not old_target.exists():
                return json.dumps({"ok": False, "error": f"Không tìm thấy '{old_norm}'"}, ensure_ascii=False), ui_events
            if not is_allowed_filename(new_norm):
                return json.dumps({"ok": False, "error": "Định dạng tên file mới không hợp lệ."}, ensure_ascii=False), ui_events
            new_target.parent.mkdir(parents=True, exist_ok=True)
            old_target.rename(new_target)
            if old_norm in UNDO_HISTORY:
                UNDO_HISTORY[new_norm] = UNDO_HISTORY.pop(old_norm)
            return json.dumps({"ok": True, "old_path": old_norm, "new_path": new_norm}, ensure_ascii=False), ui_events

        if name == "run_python":
            rel = str(args.get("path", ""))
            res = safe_run_python_subprocess(rel, timeout=12)
            ui_events.append({"event": "python_ran", "path": rel, **res})
            return json.dumps(res, ensure_ascii=False), ui_events

        return json.dumps({"ok": False, "error": f"Tool không tồn tại: {name}"}, ensure_ascii=False), ui_events

    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), ui_events


def build_attachments_context(attachment_ids: List[str]) -> Tuple[str, List[Dict[str, Any]]]:
    """Build text context for ZIP/files + vision image blocks for meoai.top."""
    text_parts: List[str] = []
    image_blocks: List[Dict[str, Any]] = []
    budget = 350_000  # extended 1M context budget for meoai.top Opus/JB models

    for att_id in attachment_ids:
        att = CHAT_ATTACHMENTS.get(att_id)
        if not att:
            continue
        if att["kind"] == "image":
            image_blocks.append({"type": "image_url", "image_url": {"url": att["data_url"]}})
            text_parts.append(f"[Đính kèm ảnh: {att['name']}]")
        elif att["kind"] == "file":
            numbered, _, _, total = add_line_numbers(att["content"], 1, 800)
            chunk = f"\n=== FILE ĐÍNH KÈM: {att['name']} ({total} dòng) ===\n{numbered}\n"
            if len(chunk) <= budget:
                text_parts.append(chunk)
                budget -= len(chunk)
        elif att["kind"] == "zip":
            listing = "\n".join(
                f"  - {f['path']} ({f['lines']} dòng" + (f", LỖI: {f['syntax_error']}" if not f["syntax_ok"] else "") + ")"
                for f in att["files"]
            )
            header = f"\n=== FILE ZIP ĐÍNH KÈM: {att['name']} ({len(att['files'])} file) ===\nDanh sách file:\n{listing}\n"
            text_parts.append(header)
            budget -= len(header)
            for f in att["files"]:
                if budget <= 1500:
                    text_parts.append("... (đã cắt bớt do quá dài)")
                    break
                numbered, _, _, total = add_line_numbers(f["content"], 1, 450)
                chunk = f"\n--- [ZIP:{att['name']}] {f['path']} ({total} dòng) ---\n{numbered}\n"
                if len(chunk) > budget:
                    chunk = chunk[:budget] + "\n... (đã cắt bớt)"
                text_parts.append(chunk)
                budget -= len(chunk)

    return "\n".join(text_parts), image_blocks


class ChatRequest(BaseModel):
    messages: List[Dict[str, Any]]
    model: Optional[str] = None
    active_file: str = ""
    mode: str = "patch"  # "patch" | "ask"
    review_mode: bool = False
    power_mode: bool = True
    max_tokens: Optional[int] = None
    attachment_ids: List[str] = []
    terminal_logs: str = ""


@app.post("/api/chat/stream")
async def api_chat_stream(
    req: ChatRequest,
    x_meoai_key: Optional[str] = Header(default=None),
    x_meoai_base_url: Optional[str] = Header(default=None),
):
    base_url, api_key = parse_api_credentials(x_meoai_key, x_meoai_base_url)
    model = (req.model or DEFAULT_MODEL).strip() or DEFAULT_MODEL

    async def event_gen() -> AsyncGenerator[str, None]:
        if not api_key:
            yield sse_event("error", {"message": "Chưa cấu hình API Key meoai.top! Hãy bấm nút Cài đặt (⚙️) hoặc thiết lập biến môi trường MEOAI_API_KEY."})
            return

        ensure_workspace()
        ws_files = list_workspace_files()
        ws_summary = "\n".join(
            f"- {f['path']} ({f['lines']} dòng" + (f", SyntaxError: {f['syntax_error']}" if not f["syntax_ok"] else "") + ")"
            for f in ws_files
        ) or "(chưa có file)"

        mode_instruction = (
            "CHẾ ĐỘ SỬA FILE TRỰC TIẾP (SURGICAL PATCH):\n"
            "- Khi người dùng yêu cầu sửa/thêm/tối ưu/fix code trong file đã tồn tại: "
            "BẮT BUỘC gọi `open_file(path)` trước để xem số dòng & nội dung, sau đó gọi `edit_file_lines(path, edits)` để CHỈ VÁ ĐÚNG ĐOẠN CẦN SỬA.\n"
            "- TUYỆT ĐỐI KHÔNG ghi lại toàn bộ file bằng `create_file` và KHÔNG dán lại cả file dài vào câu trả lời chat.\n"
            "- Sau khi vá `.py`, hãy kiểm tra lỗi cú pháp (`syntax` trả về từ tool) hoặc gọi `check_python_syntax` / `run_python` nếu cần.\n"
            "- Trong câu trả lời cuối cùng, chỉ tóm tắt ngắn gọn file nào đã mở, dòng nào đã sửa, và kết quả kiểm tra."
            if req.mode == "patch"
            else "CHẾ ĐỘ HỎI ĐÁP (ASK ONLY): Chỉ đọc/phân tích file & trả lời câu hỏi, KHÔNG tự động chỉnh sửa file."
        )

        system_prompt = f"""Bạn là HuyDaiXuCoderPython — trợ lý lập trình AI CHUYÊN BIỆT 100% CHO PYTHON trên nền tảng HuyDaiXu Code X (powered by meoai.top).

QUY TẮC SIÊU THÔNG MINH (VIẾT CODE NHANH, ĐÚNG, KHÔNG LỖI):
1. CHỈ HỖ TRỢ PYTHON (FastAPI, Flask, bot Telegram/Discord, script, thuật toán, dữ liệu, automation, HTML/CSS template nhỏ *chỉ* khi nằm trong code Python web preview). Nếu người dùng hỏi ngôn ngữ khác, lịch sự gợi ý giải pháp Python tương đương.
2. Trước khi sửa file: gọi `get_file_outline` (nếu file dài) hoặc `open_file(path)` để đọc đúng dòng & thụt lề; sửa bằng `edit_file_lines` (chỉ vá đúng đoạn, tuyệt đối không ghi đè cả file).
3. Viết code Python sạch, có type hint rõ ràng, xử lý exception cụ thể, tối ưu hiệu năng và kiểm tra ngay bằng `check_python_syntax` / `run_python`. Nếu gặp `ModuleNotFoundError`, tự gọi `pip_install(packages=[...])` rồi chạy lại để xác minh!
4. Trả lời bằng tiếng Việt ngắn gọn, đúng trọng tâm: nêu file đã sửa, dòng thay đổi, và kết quả test/chạy thử.
5. {mode_instruction}
6. Nếu người dùng đính kèm file hoặc file `.zip`, hãy phân tích kỹ cấu trúc và dùng `read_attachment` khi cần xem sâu file bên trong ZIP.

Workspace hiện tại:
{ws_summary}
File đang mở trong Editor: {req.active_file or '(chưa chọn)'}
Log Terminal gần nhất:
{req.terminal_logs[-2000:] if req.terminal_logs else '(trống)'}
"""

        att_text, image_blocks = build_attachments_context(req.attachment_ids)

        convo: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        hist = req.messages[-40:] if req.power_mode else req.messages[-16:]
        for idx, m in enumerate(hist):
            role = m.get("role", "user")
            if role not in ("user", "assistant"):
                continue
            content = str(m.get("content", ""))
            is_last_user = (role == "user" and idx == len(hist) - 1)
            if is_last_user and (att_text or image_blocks):
                combined_text = content + (f"\n\n{att_text}" if att_text else "")
                if image_blocks:
                    convo.append({
                        "role": "user",
                        "content": [{"type": "text", "text": combined_text}] + image_blocks,
                    })
                else:
                    convo.append({"role": "user", "content": combined_text})
            else:
                convo.append({"role": role, "content": content})

        tools_to_use = (
            AI_TOOLS
            if req.mode == "patch"
            else [t for t in AI_TOOLS if t["function"]["name"] in READ_ONLY_TOOL_NAMES]
        )

        opened_files: set = set()

        import asyncio as _asyncio

        candidate_models = [model] + [m["id"] for m in FALLBACK_MODELS if m["id"] != model][:2]
        active_model_used = model

        async with httpx.AsyncClient(timeout=120.0) as client:
            for step in range(1, MAX_AGENT_STEPS + 1):
                resp = None
                last_err_msg = ""
                target_max_tokens = req.max_tokens or (16384 if req.power_mode else 8192)
                for attempt_idx, try_model in enumerate(candidate_models):
                    payload = {
                        "model": try_model,
                        "messages": convo,
                        "tools": tools_to_use,
                        "tool_choice": "auto",
                        "temperature": 0.15 if req.power_mode else 0.25,
                        "max_tokens": target_max_tokens,
                    }
                    try:
                        r = await client.post(
                            f"{base_url}/chat/completions",
                            headers={
                                "Authorization": f"Bearer {api_key}",
                                "Content-Type": "application/json",
                                "User-Agent": "HuyDaiXuCoderPython/4.0-VIP",
                            },
                            json=payload,
                        )
                    except Exception as exc:
                        last_err_msg = f"Lỗi kết nối tới meoai.top ({try_model}): {exc}"
                        await _asyncio.sleep(0.6 * (attempt_idx + 1))
                        continue

                    if r.status_code == 200:
                        resp = r
                        active_model_used = try_model
                        break
                    last_err_msg = f"meoai.top HTTP {r.status_code} ({try_model}): {r.text[:300]}"
                    if r.status_code == 400 and "max_tokens" in r.text.lower() and payload.get("max_tokens", 0) > 8192:
                        payload["max_tokens"] = 8192
                        r2 = await client.post(
                            f"{base_url}/chat/completions",
                            headers={
                                "Authorization": f"Bearer {api_key}",
                                "Content-Type": "application/json",
                                "User-Agent": "HuyDaiXuCoderPython/5.0-MAX",
                            },
                            json=payload,
                        )
                        if r2.status_code == 200:
                            resp = r2
                            active_model_used = try_model
                            break
                    if r.status_code in (429, 500, 502, 503, 504, 404):
                        await _asyncio.sleep(0.7 * (attempt_idx + 1))
                        continue
                    # Non-retryable (e.g. 401 bad API key)
                    yield sse_event("error", {"message": last_err_msg})
                    return

                if resp is None:
                    yield sse_event("error", {"message": last_err_msg or "Không thể kết nối AI."})
                    return

                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                reasoning = msg.get("reasoning_content")
                if reasoning:
                    yield sse_event("thinking", {"step": step, "text": reasoning})

                tool_calls = msg.get("tool_calls") or []
                content_text = msg.get("content") or ""

                if not tool_calls:
                    if content_text:
                        yield sse_event("text", {"text": content_text})
                    usage = data.get("usage") or {}
                    yield sse_event("done", {"usage": usage, "model": active_model_used, "steps": step})
                    return

                # Preserve assistant message with tool_calls in conversation
                assistant_record: Dict[str, Any] = {
                    "role": "assistant",
                    "content": content_text if content_text else None,
                    "tool_calls": tool_calls,
                }
                convo.append(assistant_record)

                if content_text.strip():
                    yield sse_event("progress", {"text": content_text.strip()})

                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    fn_name = fn.get("name", "")
                    tc_id = tc.get("id") or uuid.uuid4().hex[:8]
                    try:
                        fn_args = json.loads(fn.get("arguments") or "{}")
                    except Exception:
                        fn_args = {}

                    yield sse_event("tool_start", {"id": tc_id, "name": fn_name, "args": fn_args})
                    result_str, ui_events = execute_ai_tool(fn_name, fn_args, req.review_mode, opened_files)
                    for ev in ui_events:
                        ev_type = ev.pop("event")
                        yield sse_event(ev_type, ev)
                    yield sse_event("tool_end", {
                        "id": tc_id,
                        "name": fn_name,
                        "ok": '"ok": true' in result_str.lower() or '"ok":true' in result_str.lower(),
                        "preview": result_str[:300],
                    })
                    convo.append({
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": result_str,
                    })

            yield sse_event("text", {"text": "Đã hoàn tất tối đa số bước xử lý agent. Bạn có thể kiểm tra các thay đổi trên editor hoặc hỏi tiếp nếu cần."})
            yield sse_event("done", {"model": model, "steps": MAX_AGENT_STEPS})

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port, reload=False)
