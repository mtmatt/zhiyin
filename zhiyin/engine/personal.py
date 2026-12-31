"""What the user's own writing taught: counts of words, word pairs, English
terms and picks, saved as JSON and shared between the user's machines, with
the words they added, blocked and had forgotten (user_words.py)."""

import collections
import json
import os
import re

import collision_stats as cs
from lm import make_segmenter, read_messages

from . import tuning
from .config import evicted_name, fetch_from_icloud, remember_shared_file, saved_shared_file, storage
from .english import ENGLISH_STOPWORDS, ENGLISH_WORD, OCCURRENCE_HASH, occurrence_key
from .lexicon import load_lexicon
from .paths import MESSAGES
from .user_words import BLOCKED, CUSTOM, LEARNED, CustomWord, UserWords, drop_key

SHARED_FILE = re.compile(r"model-[A-Za-z0-9-]+\.json")  # not "model-x 2.json" (sync conflicts)


class Counts:
    """One machine's learned counts: unigram, bigram, English term forms, and
    picks (the Zhuyin typed -> the words chosen for it); and `words`, what
    the user said on it about words (UserWords)."""

    def __init__(self):
        self.uni = collections.Counter()
        self.bi = collections.Counter()
        self.english = collections.defaultdict(collections.Counter)
        self.picks = collections.defaultdict(collections.Counter)
        self.words = UserWords()

    @classmethod
    def from_json(cls, data):
        counts = cls()
        counts.uni.update(data.get("unigram", {}))
        for key, count in data.get("bigram", {}).items():
            prev, word = key.split("\t")
            counts.bi[(prev, word)] = count
        for low, forms in data.get("english", {}).items():
            counts.english[low].update(forms)
        for symbols, words in data.get("picks", {}).items():
            counts.picks[symbols].update(words)
        counts.words = UserWords.from_json(data)
        return counts

    def to_json(self):
        return {
            "unigram": dict(self.uni),
            "bigram": {f"{p}\t{w}": c for (p, w), c in self.bi.items()},
            "english": {low: dict(forms) for low, forms in self.english.items()},
            "picks": {symbols: dict(words) for symbols, words in self.picks.items()},
            **self.words.to_json(),
        }

    def add(self, other):
        self.uni.update(other.uni)
        self.bi.update(other.bi)
        for low, forms in other.english.items():
            self.english[low].update(forms)
        for symbols, words in other.picks.items():
            self.picks[symbols].update(words)
        self.words.merge(other.words)

    def forget(self, keys):
        """Take out all that was learned of the words with these drop_keys."""
        words = {*self.uni, *(w for pair in self.bi for w in pair), *(w for ws in self.picks.values() for w in ws)}
        gone = {word for word in words if drop_key(LEARNED, word) in keys}
        for word in gone & self.uni.keys():
            del self.uni[word]
        for pair in [pair for pair in self.bi if gone.intersection(pair)]:
            del self.bi[pair]
        for symbols, words in list(self.picks.items()):
            for word in gone & words.keys():
                del words[word]
            if not words:
                del self.picks[symbols]
        for low in [low for low in self.english if drop_key(LEARNED, low) in keys]:
            del self.english[low]

    def catch_up(self, dropped):
        """Forget the words dropped (UserWords.dropped) on another machine
        since this one last did, and record that it has: what it learns
        of them from now on counts again."""
        newer = {key: at for key, at in dropped.items() if self.words.dropped.get(key, 0) < at}
        if newer:
            self.forget(newer.keys())
            self.words.dropped.update(newer)
            self.words.settle()


def read_others(shared_dir, mine, known, wait=False):
    """The counts of the other machines sharing the folder `shared_dir`:
    ({path: (mtime, Counts)} of the files new or changed since `known`
    ({path: mtime}), the paths of all of them). `mine` is this machine's
    file name. An evicted file is requested from iCloud; with `wait` it is
    read once it arrives, otherwise (while typing) it joins at a later call.
    One that cannot be read (mid-sync, not a counts file) is tried again at
    the next."""
    changed, present = {}, set()
    if not (shared_dir and os.path.isdir(shared_dir)):
        return changed, present
    names = set(os.listdir(shared_dir))
    for name in list(names):
        real = evicted_name(name)
        if real and real != mine and SHARED_FILE.fullmatch(real):
            path = os.path.join(shared_dir, real)
            if fetch_from_icloud(path, wait=wait) and os.path.exists(path):
                names.add(real)
    for name in names:
        if name == mine or not SHARED_FILE.fullmatch(name):
            continue
        path = os.path.join(shared_dir, name)
        try:
            mtime = os.path.getmtime(path)
            present.add(path)
            if known.get(path) == mtime:
                continue
            with open(path, encoding="utf-8") as f:
                changed[path] = (mtime, Counts.from_json(json.load(f)))
        except (OSError, ValueError, AttributeError, TypeError, KeyError):
            continue
    return changed, present


class PersonalModel:
    """Counts of what the user wrote: Chinese words (unigram, bigram) and English terms.

    `english` maps a lowercased term to the forms it was written in, with how
    often (DMA: {"DMA": 3}). `seen` remembers which occurrences in the text
    before the cursor were already counted, so rereading a document does not
    count its words again.

    Several machines can share their learning through `shared_dir` (a synced
    folder): each writes only its own file there, `path`, and reads every
    other model-<machine>.json in it, so no file is ever written from two
    places. `summed` adds all of them up and is what ranking reads (`uni`,
    `bi`, `english`); learning changes this machine's `own` counts and
    `summed` alike. A word forgotten on one machine is forgotten on all:
    each takes it out of its own file once it reads the others' (catch_up),
    and until then its counts are left out of the sum.
    """

    def __init__(self, path, shared_dir=None):
        self.path = path
        self.shared_dir = shared_dir
        self.own = Counts()
        self.seen = collections.OrderedDict()
        if shared_dir and not fetch_from_icloud(path):
            # Starting empty would overwrite this machine's history at the next save.
            raise RuntimeError(f"{path} is still in iCloud; keep the folder downloaded")
        if shared_dir and not os.path.exists(path) and saved_shared_file(path):
            # It was there before: the folder is not synced yet (iCloud signed
            # out, still downloading). Starting empty would write a file that
            # then fights the real one.
            raise RuntimeError(
                f"{path} is missing though counts were saved there; is iCloud Drive ready? "
                "If the file is really gone, run ime/sync.py disable, then enable."
            )
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            self.own = Counts.from_json(data)
            # Older files kept the text itself; it is hashed from now on.
            self.seen.update(
                (key if OCCURRENCE_HASH.fullmatch(key) else occurrence_key(key), None)
                for key in data.get("english_seen", []) if isinstance(key, str)
            )
        self.summed = Counts()
        # The other machines' files: path -> (mtime, Counts). At start-up, wait
        # for evicted ones: summing without them could make a new machine
        # re-seed from messages another machine already counted.
        self._others, _ = read_others(shared_dir, os.path.basename(path), {}, wait=True)
        self._sum()

    @property
    def uni(self):
        return self.summed.uni

    @property
    def bi(self):
        return self.summed.bi

    @property
    def english(self):
        return self.summed.english

    @property
    def picks(self):
        return self.summed.picks

    def learn_pick(self, symbols, word, sign=1):
        """Count `word` chosen for the Zhuyin `symbols` (sign -1 to undo)."""
        for counts in (self.own, self.summed):
            words = counts.picks[symbols]
            words[word] += sign
            if words[word] <= 0:
                del words[word]
            if not words:
                del counts.picks[symbols]

    def _sum(self):
        machines = [self.own, *(counts for _, counts in self._others.values())]
        words = UserWords()
        for counts in machines:
            words.merge(counts.words)
        self.summed = Counts()
        for counts in machines:
            counts.catch_up(words.dropped)
            self.summed.add(counts)

    # ------------------------------------------------------------ the user's own words

    @property
    def words(self):
        """The UserWords of all the machines: change them by the methods below."""
        return self.summed.words

    def add_custom(self, word, readings):
        """Add `word`, or give it other readings. It is no longer blocked, not
        even by a machine whose file has yet to arrive here."""
        now = self.words.next_time()
        self.own.words.custom[word] = CustomWord(readings, now)
        self.own.words.drop(BLOCKED, word, now)
        self._sum()

    def remove_custom(self, word):
        self.own.words.drop(CUSTOM, word, self.words.next_time())
        self._sum()

    def block(self, word):
        self.own.words.blocked[word] = self.words.next_time()
        self._sum()

    def unblock(self, word):
        self.own.words.drop(BLOCKED, word, self.words.next_time())
        self._sum()

    def forget(self, word):
        """Forget what was learned of `word`, in every letter case."""
        self.own.forget({drop_key(LEARNED, word)})
        self.own.words.drop(LEARNED, word, self.words.next_time())
        self._sum()

    def has_learned(self, word):
        return (
            word in self.uni or word.lower() in self.english or any(word in words for words in self.picks.values())
        )

    def learned_words(self):
        """[{"word", "count", "picks"}], the most used first: how often each
        word or English term was written, and picked below the first place."""
        counts = collections.Counter(self.uni)
        for forms in self.english.values():
            form = forms.most_common(1)[0][0]
            counts[form] = max(counts[form], sum(forms.values()))
        picks = collections.Counter()
        for words in self.picks.values():
            picks.update(words)
        return [
            {"word": word, "count": counts[word], "picks": picks[word]}
            for word in sorted(counts.keys() | picks.keys(), key=lambda w: (-counts[w], -picks[w], w))
        ]

    def learn_english(self, word, sign=1):
        """Count one sighting of an English term, in the form it was written.

        Returns False, counting nothing, for what is never a term: a stopword,
        or a token too short, too long or not a word. Undoing (sign -1) always
        applies.
        """
        is_term = 2 <= len(word) <= tuning.ENGLISH_MAX_LEN and ENGLISH_WORD.fullmatch(word)
        if not is_term or (sign > 0 and word.lower() in ENGLISH_STOPWORDS):
            return False
        for counts in (self.own, self.summed):
            forms = counts.english[word.lower()]
            forms[word] += sign
            if forms[word] <= 0:
                del forms[word]
            if not forms:
                del counts.english[word.lower()]
        return True

    def english_form(self, low):
        """The usual form of a learned term once it has enough sightings, else None."""
        forms = self.english.get(low)
        if forms and sum(forms.values()) >= tuning.ENGLISH_MIN_COUNT:
            return forms.most_common(1)[0][0]
        return None

    def first_sighting(self, key):
        """True once per occurrence key; remembers the last tuning.SEEN_LIMIT keys."""
        if key in self.seen:
            return False
        self.seen[key] = None
        while len(self.seen) > tuning.SEEN_LIMIT:
            self.seen.popitem(last=False)
        return True

    @property
    def total(self):
        return sum(self.uni.values())

    def learn(self, word, prev, sign=1):
        for counts in (self.own, self.summed):
            counts.uni[word] += sign
            if prev:
                counts.bi[(prev, word)] += sign
            if counts.uni[word] <= 0:
                del counts.uni[word]
            if prev and counts.bi[(prev, word)] <= 0:
                del counts.bi[(prev, word)]

    def snapshot_for_save(self):
        """Prepare a self-contained snapshot of this machine's counts and known
        peer mtimes so disk/iCloud I/O can run off the main engine lock."""
        pruned = False
        if len(self.own.english) > tuning.ENGLISH_LIMIT:
            for low in [k for k, forms in self.own.english.items() if sum(forms.values()) < 2]:
                del self.own.english[low]
                pruned = True
        data = self.own.to_json()
        data["english_seen"] = list(self.seen)
        known_mtimes = {p: m for p, (m, _) in self._others.items()}
        return (self.path, data, self.shared_dir, known_mtimes, pruned)

    @staticmethod
    def write_and_scan(snapshot, wait=False):
        """Perform the blocking write and peer scan for a snapshot (no lock needed)."""
        path, data, shared_dir, known_mtimes, pruned = snapshot
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        # The words the user writes: for this user only, whatever the umask of the caller.
        with open(tmp, "w", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600)) as f:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        if shared_dir:
            remember_shared_file(path)

        updates, present = read_others(shared_dir, os.path.basename(path), known_mtimes, wait=wait)
        return (updates, set(known_mtimes) - present, pruned)

    def apply_others(self, scan_result):
        """Merge peer updates from `write_and_scan` back under lock; returns
        whether summed counts changed."""
        updates, removed, pruned = scan_result
        changed = pruned or bool(updates) or bool(removed)
        for p in removed:
            self._others.pop(p, None)
        self._others.update(updates)
        if changed:
            self._sum()
        return changed

    def save(self):
        """Write this machine's counts, then pick up the other machines'."""
        snapshot = self.snapshot_for_save()
        result = self.write_and_scan(snapshot, wait=False)
        self.apply_others(result)

    def bootstrap(self, messages_path, readings, occ):
        """Seed the counts from the user's past messages (segmented by the lexicon)."""
        older, newer = read_messages(messages_path, make_segmenter(readings, occ))
        for sent in older + newer:
            prev = None
            for form, _ in sent:
                if all(map(cs.is_cjk, form)) and form in readings:
                    self.learn(form, prev)
                    prev = form
                else:
                    prev = None


def load_personal(path=None, messages=MESSAGES, readings=None, occ=None):
    """The saved personal model, or one seeded from past messages on first run.

    With sync on (see ime/sync.py) the counts live in the shared folder, one
    file per machine; with no `path` given, the configured place is used.
    """
    shared = None
    if path is None:
        path, shared, _ = storage()
    personal = PersonalModel(path, shared_dir=shared)
    # Only when no machine has counts yet: another one's file may already hold
    # the same messages.
    if not personal.uni and messages and os.path.exists(messages):
        if readings is None:
            occ, readings = load_lexicon()
        personal.bootstrap(messages, readings, occ)
        personal.save()
    return personal
