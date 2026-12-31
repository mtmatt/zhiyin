"""The settings file, this machine's id, and where its counts live (its own
file, or with sync on one in a folder shared with the user's other machines)."""

import collections
import json
import os
import re
import socket
import subprocess
import time
import uuid

import platforms

from .paths import CONFIG, DEFAULT_LOG, OLD_SUPPORT, PERSONAL, SUPPORT

SHARED_MARK = os.path.join(SUPPORT, "shared-counts")  # the shared counts file this machine wrote


def read_config():
    """The settings in CONFIG ({} when there are none). Keys:
      sync_dir  the shared folder for the counts (ime/sync.py enable)
      log       true: keep the typing log at DEFAULT_LOG; a path: keep it
                there; false or absent: no log (ime/settings.py log on|off)
      enabled_packs  ids of the domain packs turned on; absent: none
                (packs.py, ime/settings.py packs)
    """
    adopt_old_support()
    try:
        with open(CONFIG, encoding="utf-8") as f:
            config = json.load(f)
    except FileNotFoundError:
        return {}
    return config if isinstance(config, dict) else {}


def write_config(**changes):
    """Set the given keys of CONFIG (None removes one), keeping the others;
    written aside and moved into place, so a reader never sees half a file."""
    config = read_config()
    for key, value in changes.items():
        if value is None:
            config.pop(key, None)
        else:
            config[key] = value
    os.makedirs(SUPPORT, mode=0o700, exist_ok=True)
    tmp = CONFIG + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)
    os.replace(tmp, CONFIG)


def log_path(config=None):
    """Where the typing log goes, or None when it is off (the default).

    It is on only when CONFIG says "log": true (DEFAULT_LOG) or names a file
    ("log": "~/somewhere/ime_log.jsonl"). ime/server.py writes it and
    ime/log_report.py reads it from here."""
    setting = (read_config() if config is None else config).get("log")
    if isinstance(setting, str) and setting:
        return os.path.abspath(os.path.expanduser(setting))
    return DEFAULT_LOG if setting is True else None


def adopt_old_support():
    """Move the files that outlive a restart (the sync setting, this machine's
    id, the shared-counts mark) from OLD_SUPPORT into SUPPORT, where SUPPORT
    has none of its own: without them a machine that synced would fall back
    to its own counts under a new id. read_config() (so storage()) and
    machine_id() run it first, so no entry point reads either before it."""
    if not os.path.isdir(OLD_SUPPORT):
        return
    os.makedirs(SUPPORT, mode=0o700, exist_ok=True)
    for name in ("config.json", "machine-id", "shared-counts"):
        old, new = os.path.join(OLD_SUPPORT, name), os.path.join(SUPPORT, name)
        if os.path.exists(old) and not os.path.exists(new):
            os.replace(old, new)


class Storage(collections.namedtuple("Storage", "path shared_dir machine")):
    """Where this machine's counts live: its file, the shared folder (None
    when sync is off) and this machine's id (None when sync is off)."""


def storage():
    """The configured Storage: PERSONAL (data/personal/model.json, or in
    SUPPORT for a bundled run), or with sync on (see ime/sync.py) this
    machine's model-<machine>.json in the shared folder."""
    shared = read_config().get("sync_dir")
    if not shared:
        return Storage(PERSONAL, None, None)
    ident = machine_id()
    return Storage(os.path.join(shared, f"model-{ident}.json"), shared, ident)


def machine_id():
    """A stable name for this machine: host name plus a random tag, made once.

    It is remade if the hardware changed (a Mac restored from another's
    backup must not share that one's file).
    """
    adopt_old_support()
    path = os.path.join(SUPPORT, "machine-id")
    hw = platforms.hardware_uuid()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            lines = f.read().split()
        if lines and (len(lines) < 2 or not hw or lines[1] == hw):
            return lines[0]  # (an ioreg failure is no reason to change ids)
    host = re.sub(r"[^A-Za-z0-9-]", "", socket.gethostname().split(".")[0]) or "mac"
    ident = f"{host}-{uuid.uuid4().hex[:6]}"
    os.makedirs(SUPPORT, mode=0o700, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{ident}\n{hw}\n")
    return ident


def remember_shared_file(path):
    """Note that this machine's counts file exists in the shared folder."""
    if saved_shared_file(path):
        return
    os.makedirs(SUPPORT, mode=0o700, exist_ok=True)
    with open(SHARED_MARK, "w", encoding="utf-8") as f:
        f.write(path)


def forget_shared_file():
    """Forget which shared counts file this machine wrote (sync turned off,
    or its file is gone for good)."""
    try:
        os.remove(SHARED_MARK)
    except FileNotFoundError:
        pass


def saved_shared_file(path):
    """Whether this machine saved its counts at `path` before."""
    try:
        with open(SHARED_MARK, encoding="utf-8") as f:
            return f.read() == path
    except OSError:
        return False


def evicted_name(name):
    """The file an iCloud placeholder (.<name>.icloud) stands for, else None."""
    if name.startswith(".") and name.endswith(".icloud"):
        return name[1 : -len(".icloud")]
    return None


def fetch_from_icloud(path, wait=True):
    """If iCloud evicted `path` (leaving .<name>.icloud), ask for it back.

    Returns False only if it is still just a placeholder (after waiting up to
    10 seconds, or at once with wait=False); True otherwise (present, or
    simply not there yet).
    """
    folder, name = os.path.split(path)
    placeholder = os.path.join(folder, f".{name}.icloud")
    if os.path.exists(path) or not os.path.exists(placeholder) or not platforms.MAC:
        return True
    subprocess.Popen(["brctl", "download", path],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not wait:
        return False
    for _ in range(100):
        if os.path.exists(path):
            return True
        time.sleep(0.1)
    return False
