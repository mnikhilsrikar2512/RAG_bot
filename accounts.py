"""Logins for the web chat. Each user gets a private folder under data/."""
import getpass
import hashlib
import hmac
import json
import os
import re
import sys

USERS_PATH = "users.json"


def load_users():
    if not os.path.exists(USERS_PATH):
        return {}
    with open(USERS_PATH, encoding="utf-8") as f:
        return json.load(f)


def save_users(users):
    temp = USERS_PATH + ".tmp"
    with open(os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)
    os.replace(temp, USERS_PATH)


def hash_password(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1).hex()


def add_user(name, password):
    # The name becomes a folder, and lower case keeps "Ana" and "ana" from sharing one on macOS
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name):
        raise ValueError("Use lower-case letters, digits, - and _ for the user name.")
    if len(password) < 10:
        raise ValueError("Use a password of at least 10 characters.")
    salt = os.urandom(16)
    save_users({**load_users(), name: {"salt": salt.hex(), "hash": hash_password(password, salt)}})


def remove_user(name):
    users = load_users()
    if name not in users:
        raise ValueError(f"There is no user called {name}.")
    del users[name]
    save_users(users)


def check(name, password):
    user = load_users().get(name)
    # Hash even for an unknown name, so the response time does not reveal who has an account
    salt = bytes.fromhex(user["salt"]) if user else b"no such user"
    return hmac.compare_digest(hash_password(password, salt), user["hash"] if user else "")


def home_for(name):
    """The folder with this user's documents and index. Without logins it is the project folder."""
    return os.path.join("data", name) if name else "."


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in {"add", "remove"}:
        sys.exit("Usage: python accounts.py add|remove NAME")
    try:
        if sys.argv[1] == "add":
            add_user(sys.argv[2], getpass.getpass("Password: "))
        else:
            remove_user(sys.argv[2])
            print(f"Removed. Restart the app to end open sessions. Their documents are still in "
                  f"{home_for(sys.argv[2])}: delete that folder before giving the name to someone else.")
    except ValueError as e:
        sys.exit(str(e))
