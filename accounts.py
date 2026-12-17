"""The people who may use ViMax Studio: names, passwords, roles and sign-in sessions.

Roles:  admin   everything, and adds or removes people
        editor  makes and changes films
        viewer  watches films, changes nothing

users.json holds the accounts (passwords only as scrypt hashes), sessions.json who is signed in (only hashes of the
session keys); both are private (chmod 600). Sessions last 30 days and survive a restart of the studio.

From the server's shell, for the first admin or a lost password:
    .venv/bin/python accounts.py add NAME ROLE      makes the account and prints a new password
    .venv/bin/python accounts.py password NAME      gives the account a new password and prints it
    .venv/bin/python accounts.py remove NAME
    .venv/bin/python accounts.py list
The running studio sees these changes at once; no restart is needed.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
USERS = Path(os.environ.get("STUDIO_USERS", ROOT / "users.json"))
SESSIONS = USERS.with_name("sessions.json")
ROLES = ("admin", "editor", "viewer")
SESSION_SECONDS = 30 * 24 * 3600
MAX_FAILS, FAIL_SECONDS = 5, 600  # 5 wrong passwords: that name, or that computer, waits 10 minutes
_lock = threading.RLock()
_fails: dict[str, list[float]] = {}


def _load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(path: Path, data: dict):
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def _hash(password: str, salt: bytes) -> str:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2 ** 14, r=8, p=1, dklen=32).hex()


def _clean(name: str) -> str:
    name = str(name or "").strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{1,29}", name):
        raise ValueError("A name is 2 to 30 letters, digits, dots, dashes or underscores.")
    return name


def _check_password(password: str) -> str:
    password = str(password or "")
    if not 8 <= len(password) <= 200:
        raise ValueError("A password is at least 8 characters long.")
    return password


def _admins(users: dict) -> list[str]:
    return [n for n, u in users.items() if u.get("role") == "admin"]


# ---------- accounts ----------

def people() -> list[dict]:
    return [{"name": n, "role": u.get("role"), "created": u.get("created")} for n, u in sorted(_load(USERS).items())]


def add(name: str, password: str, role: str):
    name, password = _clean(name), _check_password(password)
    if role not in ROLES:
        raise ValueError("unknown role")
    with _lock:
        users = _load(USERS)
        if name in users:
            raise ValueError(f"There already is an account called {name}.")
        salt = secrets.token_bytes(16)
        users[name] = {"role": role, "salt": salt.hex(), "hash": _hash(password, salt), "created": int(time.time())}
        _save(USERS, users)
    return name


def set_password(name: str, password: str, keep_session: str | None = None):
    """A new password signs the account out everywhere (except the session that changed it)."""
    password = _check_password(password)
    with _lock:
        users = _load(USERS)
        if name not in users:
            raise ValueError("That account does not exist.")
        salt = secrets.token_bytes(16)
        users[name].update(salt=salt.hex(), hash=_hash(password, salt))
        _save(USERS, users)
        sign_out_everywhere(name, keep_session)


def set_role(name: str, role: str):
    if role not in ROLES:
        raise ValueError("unknown role")
    with _lock:
        users = _load(USERS)
        if name not in users:
            raise ValueError("That account does not exist.")
        if users[name]["role"] == "admin" and role != "admin" and _admins(users) == [name]:
            raise ValueError("This is the only admin; make someone else an admin first.")
        users[name]["role"] = role
        _save(USERS, users)


def remove(name: str):
    with _lock:
        users = _load(USERS)
        if name not in users:
            raise ValueError("That account does not exist.")
        if _admins(users) == [name]:
            raise ValueError("This is the only admin; make someone else an admin first.")
        del users[name]
        _save(USERS, users)
        sign_out_everywhere(name)


def _right_password(name: str, password: str) -> bool:
    user = _load(USERS).get(name)
    # a name that does not exist takes as long to refuse as a wrong password
    salt, known = (bytes.fromhex(user["salt"]), user["hash"]) if user else (b"\0" * 16, "")
    return hmac.compare_digest(_hash(str(password or "")[:200], salt), known) and bool(user)


# ---------- signing in ----------

def _blocked(key: str) -> int:
    recent = [t for t in _fails.get(key, []) if time.time() - t < FAIL_SECONDS]
    _fails[key] = recent
    return int(FAIL_SECONDS - (time.time() - recent[0])) if len(recent) >= MAX_FAILS else 0


def sign_in(name: str, password: str, address: str = "") -> str:
    """The session key for the cookie; raises ValueError with words for the person."""
    name = str(name or "").strip().lower()[:30]
    with _lock:
        wait = max(_blocked("name:" + name), _blocked("from:" + address))
        if wait:
            raise ValueError(f"Too many wrong passwords. Try again in {wait // 60 + 1} minutes.")
    if not _right_password(name, password):
        with _lock:
            for key in ("name:" + name, "from:" + address):
                _fails.setdefault(key, []).append(time.time())
        raise ValueError("Wrong name or password.")
    key = secrets.token_urlsafe(32)
    with _lock:
        _fails.pop("name:" + name, None)
        sessions = {k: s for k, s in _load(SESSIONS).items() if s.get("until", 0) > time.time()}
        sessions[hashlib.sha256(key.encode()).hexdigest()] = {"name": name, "until": int(time.time()) + SESSION_SECONDS}
        _save(SESSIONS, sessions)
    return key


def who(key: str | None) -> dict | None:
    """{"name", "role"} of the person holding this session key, or None."""
    if not key:
        return None
    session = _load(SESSIONS).get(hashlib.sha256(key.encode()).hexdigest())
    if not session or session.get("until", 0) < time.time():
        return None
    user = _load(USERS).get(session["name"])
    return {"name": session["name"], "role": user["role"]} if user else None


def sign_out(key: str | None):
    if not key:
        return
    with _lock:
        sessions = _load(SESSIONS)
        if sessions.pop(hashlib.sha256(key.encode()).hexdigest(), None):
            _save(SESSIONS, sessions)


def sign_out_everywhere(name: str, keep_session: str | None = None):
    keep = hashlib.sha256(keep_session.encode()).hexdigest() if keep_session else None
    with _lock:
        sessions = _load(SESSIONS)
        left = {k: s for k, s in sessions.items() if s.get("name") != name or k == keep}
        if len(left) != len(sessions):
            _save(SESSIONS, left)


def change_own_password(name: str, current: str, new: str, session: str):
    if not _right_password(name, current):
        raise ValueError("The current password is not right.")
    set_password(name, new, keep_session=session)


def main():
    cmd, args = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if cmd == "list":
        for p in people():
            print(f"{p['name']:<32}{p['role']}")
    elif cmd == "add" and len(args) == 2:
        password = secrets.token_urlsafe(12)
        print(f"account {add(args[0], password, args[1])} ({args[1]}) made. Password: {password}")
    elif cmd == "password" and len(args) == 1:
        password = secrets.token_urlsafe(12)
        set_password(_clean(args[0]), password)
        print(f"new password for {args[0]}: {password}")
    elif cmd == "remove" and len(args) == 1:
        remove(_clean(args[0]))
        print(f"account {args[0]} removed")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        sys.exit(str(exc))
