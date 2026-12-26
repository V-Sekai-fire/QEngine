"""CPU test of the reply tokens kept beside the disk cache (Generator.save_replies / load_replies). No GPU, no model.

  python3 tests/test_glimmer_replies.py"""
import array
import collections
import json
import os
import sys
import tempfile
import threading
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from core.generator import Generator, Reply  # noqa: E402

bad = 0


def check(name, ok, got=""):
    global bad
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {got if not ok else ''}", flush=True)


def gen(d, cut=("<|start|>assistant",)):
    g = Generator.__new__(Generator)
    g.args, g.seg_cut, g.seg_lock = types.SimpleNamespace(disk_cache=d), cut, threading.Lock()
    g.replies, g.gen_turn_tokens = collections.OrderedDict(), 0
    return g


with tempfile.TemporaryDirectory() as d:
    a = gen(d)
    a.replies[b"\1" * 16] = [Reply(array.array("i", [5, 6, 7])), Reply(array.array("i", [8]))]
    a.replies[b"\2" * 16] = [Reply(array.array("i", range(1000)))]
    a.save_replies()
    path = os.path.join(d, "replies.json")
    b = gen(d)
    b.load_replies()
    check("the same replies in the same order", [(k, [list(r.ids) for r in v]) for k, v in b.replies.items()] == [(k, [list(r.ids) for r in v]) for k, v in a.replies.items()])
    check("their tokens are counted", b.gen_turn_tokens == 1004, b.gen_turn_tokens)
    check("nothing else stays behind", os.listdir(d) == ["replies.json"], os.listdir(d))
    good = open(path).read()
    for name, text in (("cut", good[:len(good) // 2]), ("empty", ""), ("another version", json.dumps({"version": 9, "replies": 1})), ("not what it says", '{"version": 1, "replies": [["zz", [3]]]}'), ("a list", "[]")):
        open(path, "w").write(text)
        c = gen(d)
        c.load_replies()
        check(f"a damaged file ({name}): goes on without", not c.replies and c.gen_turn_tokens == 0)
    os.remove(path)
    for name, g in (("no disk cache", gen("")), ("a format that finds replies by text", gen(d, None))):
        g.replies = a.replies
        g.save_replies()
        g.load_replies()
        check(f"{name}: no file", os.listdir(d) == [], os.listdir(d))
    g = gen(os.path.join(d, "gone"))
    g.save_replies()
    check("a directory that is not there: no exception", True)
print("all passed" if not bad else f"{bad} failed")
sys.exit(bad != 0)
