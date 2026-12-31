#!/usr/bin/env python3
"""Show or change the input method's settings (engine.CONFIG).

  status          show every setting
  log on          keep the typing log (ime_log.jsonl) at its default place:
                  data/personal/ for this checkout, ~/Library/Application
                  Support/Zhiyin/ for the installed app
  log PATH        keep the typing log at PATH instead
  log off         stop logging (the default); the log already written stays
  import-counts PATH
                  add the learned counts in PATH (e.g. a checkout's
                  data/personal/model.json) to this one's counts file, by the
                  larger value of each count
  packs list      show the optional domain packs and which are on
  packs enable ID, packs disable ID
                  turn a pack on or off (all are off by default)
  packs import PATH
                  add a pack of your own: a folder with pack.json,
                  lexicon.txt and counts.occ (zhiyin/engine/packs.py).
                  It stays off until enabled
  packs remove ID delete a pack you imported
  words list [TEXT]
                  show the words you added, those never offered, and those
                  learned from use with their counts (with TEXT in them)
  words add WORD [ZHUYIN]
                  add a word, e.g. words add 知音 "ㄓ ㄧㄣ"; without Zhuyin,
                  its characters' usual readings
  words remove WORD
                  take out a word you added
  words block WORD, words unblock WORD
                  never offer a word, or offer it again
  words forget WORD
                  forget what was learned of a word

The typing log records each word committed or given up, with the keys typed
and up to 50 characters of the text before it, for ime/log_report.py. It
never leaves this machine, but it does hold what you typed, so it is off
unless you turn it on. Changing it stops the ranking daemon, so the new
setting applies at once: the input method starts it again on the next
keystroke. The sync folder (ime/sync.py) is a setting too, and stays as it is.

import-counts stops the ranking daemon the same way, so it saves first and
cannot write its older counts over the merged file afterwards. With sync on,
the counts go into this machine's file in the sync folder.

A change to the packs or the words reaches a running daemon at once, without
stopping it. The words are kept with the counts, in the counts file.

Usage: .venv/bin/python ime/settings.py status | log on|off|PATH | import-counts PATH
       | packs list | packs enable|disable|remove ID | packs import PATH
       | words list [TEXT] | words add WORD [ZHUYIN] | words remove|block|unblock|forget WORD
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "zhiyin"))
sys.path.insert(0, HERE)  # sync, beside this file (not on the path under python -I)
import engine as eg  # noqa: E402
import platforms  # noqa: E402
import sync  # noqa: E402

PACK_ACTIONS = ("list", "enable", "disable", "import", "remove")
# words ACTION -> (the daemon's operation, what to say when it is done, and when it was so already)
WORD_ACTIONS = {
    "list": ("list_user_words", None, None),
    "add": ("add_custom_word", "added", "was added already"),
    "remove": ("remove_custom_word", "removed", "is not a word you added"),
    "block": ("block_word", "will not be offered", "is blocked already"),
    "unblock": ("unblock_word", "will be offered again", "is not blocked"),
    "forget": ("forget_word", "forgotten", "was never learned"),
}


def reload_daemon_packs():
    """Have a running daemon read the packs again; says what became of it."""
    try:
        reply = platforms.request({"op": "reload_packs"}, timeout=10)
    except TimeoutError:
        print("the ranking daemon is busy and did not answer; if the change does not show, restart it")
        return
    except (OSError, ValueError):  # none is running, or it is starting or stopping
        print("the ranking daemon is not running; it reads the packs when it starts")
        return
    if reply.get("ok"):
        print("the ranking daemon uses the change now")
    else:
        print(f"the ranking daemon did not take the change ({reply.get('error')}); restart it")


def list_packs():
    enabled = eg.enabled_packs()
    packs = eg.find_packs()
    for pack in packs.values():
        state = "on " if pack.id in enabled else "off"
        origin = "" if pack.builtin else "  (imported)"
        print(f"[{state}] {pack.id}  {pack.name}  {pack.count} words{origin}\n      {pack.description}")
    for ident in enabled:
        if ident not in packs:
            print(f"[on ] {ident}  (not installed)")
    if not packs:
        print("no domain packs")


def change_packs(action, target):
    """packs enable, disable, import and remove."""
    enabled = eg.enabled_packs()
    try:
        if action == "enable":
            eg.enable_pack(target)
            print(f"{target}: on")
        elif action == "disable":
            if target not in enabled:
                print(f"{target} is off already")
                return
            eg.disable_pack(target)
            print(f"{target}: off")
        elif action == "import":
            pack = eg.import_pack(os.path.abspath(os.path.expanduser(target)))
            print(f"imported {pack.id} ({pack.name}), {pack.count} words, to {pack.folder}")
            if pack.id not in enabled:
                print(f"turn it on with: packs enable {pack.id}")
                return  # nothing the daemon uses changed
        else:
            eg.remove_pack(target)
            print(f"removed {target}")
    except eg.PackError as exc:
        sys.exit(f"{exc}; nothing changed")
    except OSError as exc:
        sys.exit(f"packs {action} failed: {exc}")
    reload_daemon_packs()


def ask_about_words(request):
    """The reply to one of engine.USER_WORD_OPS: from the running daemon, which
    holds the counts, or worked out here on the counts file without one."""
    try:
        return platforms.request(request, timeout=10)
    except TimeoutError:
        sys.exit("the ranking daemon is busy and did not answer; look with words list before trying again")
    except (OSError, ValueError):  # none is running, or it is starting or stopping
        pass
    if request["op"] == "list_user_words":
        return answer_without_daemon(request)
    lock = sync.hold_daemon_lock()  # none may start meanwhile and save over the change
    reply = answer_without_daemon(request)
    lock.close()
    return reply


def answer_without_daemon(request):
    engine = eg.Engine(eg.load_personal(messages=None), use_lm=False, packs=eg.enabled_packs())
    reply = eg.answer_user_words(engine, request)
    if reply.get("changed"):
        engine.personal.save()
    return reply


def print_words(reply):
    print(f"added by you: {len(reply['custom'])}")
    for entry in reply["custom"]:
        print(f"  {entry['word']}  {' / '.join(entry['readings'])}")
    print(f"never offered: {len(reply['blocked'])}")
    for word in reply["blocked"]:
        print(f"  {word}")
    print(f"learned from use: {reply['learned_total']}")
    for entry in reply["learned"]:
        picks = f", picked {entry['picks']}" if entry["picks"] else ""
        print(f"  {entry['word']}  {entry['count']}{picks}")


def change_words(action, word, reading):
    """words add, remove, block, unblock and forget."""
    op, done, already = WORD_ACTIONS[action]
    reply = ask_about_words({"op": op, "word": word, "reading": reading, "query": word})
    if not reply.get("ok"):
        sys.exit(f"{reply.get('error')}; nothing changed")
    if not reply["changed"]:
        print(f"{word} {already}")
        return
    readings = [entry["readings"] for entry in reply["custom"] if entry["word"] == word] if action == "add" else []
    print(f"{word}: {done}" + "".join(f", read {' / '.join(rs)}" for rs in readings))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["status", "log", "import-counts", "packs", "words"])
    ap.add_argument(
        "value", nargs="?",
        help=f"log: on, off or a file path; import-counts: a counts file; packs: {', '.join(PACK_ACTIONS)}; "
             f"words: {', '.join(WORD_ACTIONS)}",
    )
    ap.add_argument("target", nargs="?", help="packs: a pack's id, or for import its folder; words: the word")
    ap.add_argument("reading", nargs="*", help="words add: the word's Zhuyin")
    args = ap.parse_args()
    if args.reading and (args.command, args.value) != ("words", "add"):
        ap.error("too many values")
    os.umask(0o077)

    if args.command == "status":
        config = eg.read_config()
        print(f"settings file: {eg.CONFIG}")
        print(f"counts file: {eg.storage().path}")
        print(f"sync folder: {config.get('sync_dir') or 'off'}")
        print(f"typing log: {eg.log_path(config) or 'off'}")
        print(f"domain packs: {', '.join(eg.enabled_packs()) or 'off'}")
        return

    if args.command == "packs":
        if args.value not in PACK_ACTIONS:
            ap.error(f"packs needs one of {', '.join(PACK_ACTIONS)}")
        if (args.target is None) != (args.value == "list"):
            ap.error("packs list takes nothing more" if args.value == "list" else
                     f"packs {args.value} needs {'a folder' if args.value == 'import' else 'a pack id'}")
        if args.value == "list":
            list_packs()
        else:
            change_packs(args.value, args.target)
        return
    if args.command == "words":
        if args.value not in WORD_ACTIONS:
            ap.error(f"words needs one of {', '.join(WORD_ACTIONS)}")
        if args.value == "list":
            reply = ask_about_words({"op": "list_user_words", "query": args.target or ""})
            if not reply.get("ok"):
                sys.exit(f"the words cannot be listed: {reply.get('error')}")
            print_words(reply)
        elif args.target is None:
            ap.error(f"words {args.value} needs a word")
        else:
            change_words(args.value, args.target, " ".join(args.reading))
        return
    if args.target is not None:
        ap.error(f"{args.command} takes one value")

    if args.command == "import-counts":
        if not args.value:
            ap.error("import-counts needs a counts file")
        src = os.path.abspath(os.path.expanduser(args.value))
        if not os.path.isfile(src):
            sys.exit(f"{src} does not exist; nothing changed")
        now = eg.storage()
        dst = now.path
        if src == os.path.abspath(dst):
            sys.exit(f"{src} is already the counts file; nothing changed")
        lock = sync.hold_daemon_lock()  # it saves, then cannot start meanwhile
        if not eg.fetch_from_icloud(dst):
            sys.exit(f"{dst} is in iCloud only; download it first. Nothing changed")
        os.makedirs(os.path.dirname(dst), mode=0o700, exist_ok=True)
        sync.put_counts(src, dst)
        if now.shared_dir:
            eg.remember_shared_file(dst)  # as sync.py enable does
        lock.close()
        return

    if not args.value:
        ap.error("log needs on, off or a file path")
    if args.value == "on":
        setting = True
    elif args.value == "off":
        setting = None  # removed: off is the default
    else:
        setting = os.path.abspath(os.path.expanduser(args.value))
    lock = sync.hold_daemon_lock()  # it reads the setting when it starts
    eg.write_config(log=setting)
    lock.close()
    print(f"typing log: {eg.log_path() or 'off'}")


if __name__ == "__main__":
    main()
