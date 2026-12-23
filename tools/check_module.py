"""Check one team's module scope in the local branch and index. Read-only."""
import argparse
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BLOCKED_DIRS = {
    ".git", ".ssh", ".venv", "venv", "env", "__pycache__", "checkpoints",
    "weights", "runs", "outputs", "inputs", "data", "node_modules",
}
BLOCKED_SUFFIXES = {
    ".wav", ".mp3", ".m4a", ".flac", ".mp4", ".mov", ".avi", ".mkv",
    ".pt", ".pth", ".ckpt", ".pkl", ".onnx", ".safetensors", ".ply",
    ".npz", ".npy", ".pem", ".key", ".log", ".zip", ".tar", ".gz", ".7z",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def issue(path, module, status, mode):
    parts = PurePosixPath(path).parts
    if len(parts) < 3 or parts[:2] != ("modules", module):
        return "超出模組目錄"
    if status == "D":
        return None
    if mode not in ("100644", "100755"):
        return "連結、巢狀儲存庫或未解決的衝突"
    name = parts[-1].lower()
    if name.startswith(".env") or name in {"id_rsa", "id_ed25519", "credentials.json"}:
        return "可能包含登入資訊"
    if any(part.lower() in BLOCKED_DIRS for part in parts[2:-1]):
        return "執行環境、輸入或暫存資料夾"
    if PurePosixPath(name).suffix in BLOCKED_SUFFIXES:
        return "素材、環境檔或大型產物"
    return None


def inspect_diff(module, label, *args):
    # Disable rename detection so moving someone else's file exposes the deletion.
    raw = git("diff", "--raw", "-z", "--no-renames", *args, "--")
    entries = iter(raw.split(b"\0")[:-1])
    errors = 0
    for header in entries:
        _, mode, _, _, status = header.decode("ascii").split()
        path = next(entries).decode("utf-8", "replace")
        reason = issue(path, module, status, mode)
        if reason:
            errors += 1
            print(f"{label}  {status}  {path!r}  {reason}", file=sys.stderr)
    return errors


def main():
    parser = argparse.ArgumentParser(description="檢查分支與暫存區是否只修改自己的模組。")
    parser.add_argument("module", help="例如 enhancement")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9_]*", args.module):
        parser.error("模組名請用小寫英文開頭，僅使用小寫英文、數字和底線。")
    try:
        branch = git("branch", "--show-current").decode().strip()
        if not branch or branch == "main":
            parser.error("請切換到自己的功能分支。")
        base = git("merge-base", "origin/main", "HEAD").decode().strip()
        errors = inspect_diff(args.module, "分支", base, "HEAD")
        errors += inspect_diff(args.module, "暫存區", "--cached", "HEAD")
    except subprocess.CalledProcessError:
        parser.error("無法讀取分支，請確認 Git 狀態並先執行 git fetch origin。")
    if errors:
        print(f"發現 {errors} 項需要確認的變更。", file=sys.stderr)
        return 1
    print(f"路徑檢查通過  modules/{args.module}/  只檢查分支與暫存區")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
