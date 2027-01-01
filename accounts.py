"""Logins and plans for the web chat. Each user gets a private folder under data/."""
import getpass
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import time
from threading import Lock

USERS_PATH = os.path.join("data", "users.json")

# What each plan allows. Change these to match what you sell.
PLANS = {
    "free": {"questions": 50, "documents": 3},    # questions are per calendar month
    "pro": {"questions": 1000, "documents": 50},
}

MAX_FAILURES = 10
LOCK_SECONDS = 15 * 60

# shortcut: these only protect one running app, move users and usage to a database before running several
_lock = Lock()
_failures = {}


def load_users():
    if not os.path.exists(USERS_PATH):
        return {}
    with open(USERS_PATH, encoding="utf-8") as f:
        return json.load(f)


def save_users(users):
    os.makedirs(os.path.dirname(USERS_PATH), exist_ok=True)
    temp = USERS_PATH + ".tmp"
    with open(os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)
    os.replace(temp, USERS_PATH)


def hash_password(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1).hex()


def add_user(name, password):
    """Adds a user on the free plan, or gives an existing one a new password."""
    # The name becomes a folder, and lower case keeps "Ana" and "ana" from sharing one on macOS
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name):
        raise ValueError("Use lower-case letters, digits, - and _ for the user name.")
    if len(password) < 10:
        raise ValueError("Use a password of at least 10 characters.")
    salt = os.urandom(16)
    with _lock:
        users = load_users()
        users[name] = {"plan": "free", **users.get(name, {}),
                       "salt": salt.hex(), "hash": hash_password(password, salt)}
        save_users(users)


def set_plan(name, plan):
    if plan not in PLANS:
        raise ValueError(f"Choose one of these plans: {', '.join(PLANS)}.")
    with _lock:
        users = load_users()
        if name not in users:
            raise ValueError(f"There is no user called {name}.")
        users[name]["plan"] = plan
        save_users(users)


def change_password(name, old, new):
    if not check(name, old):
        raise ValueError("The current password is not right.")
    add_user(name, new)


def set_share(name, on):
    """Turns the public chat page on with a new secret address, or off."""
    with _lock:
        users = load_users()
        users[name]["share"] = secrets.token_urlsafe(16) if on else None
        save_users(users)
        return users[name]["share"]


def find_share(token):
    """Returns the user whose public chat page this is, or None."""
    for name, user in load_users().items():
        if user.get("share") and hmac.compare_digest(user["share"].encode(), token.encode()):
            return name


def remove_user(name):
    with _lock:
        users = load_users()
        if name not in users:
            raise ValueError(f"There is no user called {name}.")
        del users[name]
        save_users(users)


def check(name, password):
    user = load_users().get(name)
    # Hash even for an unknown name, so the response time does not reveal who has an account
    salt = bytes.fromhex(user["salt"]) if user else b"no such user"
    correct = hmac.compare_digest(hash_password(password, salt), user["hash"] if user else "")
    if not user:
        return False
    with _lock:
        recent = [t for t in _failures.get(name, []) if t > time.time() - LOCK_SECONDS]
        if len(recent) >= MAX_FAILURES:
            return False
        _failures[name] = [] if correct else recent + [time.time()]
    return correct


def home_for(name):
    """The folder with this user's documents and index. Without logins it is the project folder."""
    return os.path.join("data", name) if name else "."


def plan_of(name):
    """Returns (plan name, its limits), or None when the app runs without logins."""
    if not name:
        return None
    plan = load_users().get(name, {}).get("plan", "free")
    return plan, PLANS[plan]


def read_usage(name):
    path = os.path.join(home_for(name), "usage.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def questions_used(name):
    return read_usage(name).get(time.strftime("%Y-%m"), 0)


def count_question(name, change=1):
    """Counts one question against the monthly limit. Use -1 to give back one that failed."""
    if not name:
        return
    with _lock:
        used = questions_used(name)
        if change > 0 and used >= plan_of(name)[1]["questions"]:
            raise ValueError("You have used all the questions in your plan for this month.")
        usage = {**read_usage(name), time.strftime("%Y-%m"): max(0, used + change)}
        os.makedirs(home_for(name), exist_ok=True)
        path = os.path.join(home_for(name), "usage.json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(usage, f)
        os.replace(path + ".tmp", path)


if __name__ == "__main__":
    if [len(sys.argv), *sys.argv[1:2]] not in ([3, "add"], [3, "remove"], [4, "plan"]):
        sys.exit("Usage: python accounts.py add NAME | remove NAME | plan NAME PLAN")
    try:
        if sys.argv[1] == "plan":
            set_plan(sys.argv[2], sys.argv[3])
        elif sys.argv[1] == "add":
            add_user(sys.argv[2], getpass.getpass("Password: "))
        else:
            remove_user(sys.argv[2])
            print(f"Removed. Restart the app to end open sessions. Their documents are still in "
                  f"{home_for(sys.argv[2])}: delete that folder before giving the name to someone else.")
    except ValueError as e:
        sys.exit(str(e))
