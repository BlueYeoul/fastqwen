#!/usr/bin/env python3
"""End-to-end checks against a running `fastqwen serve` (standard library only).

    fastqwen serve -m Qwen4-35B-A3B-FP8 --draft mtp --port 8080
    python3 tests/server_test.py --url http://127.0.0.1:8080 [--needle]

1. prefix cache: follow-up turn, edited last message, exact regenerate, switching back to an earlier branch, and a
   short unrelated request (a chat UI's title generation) between two turns of a long conversation (cache lanes)
2. robustness: concurrent requests, client disconnect mid-stream, over-long prompt, malformed input
3. --needle: three facts hidden at 10 / 50 / 90 % depth of a ~44k-token prompt (slow: ~45 s of prefill)
4. --vision: image inputs (generated PNGs): left/right shapes and colors, the prefix cache across a re-sent image and a
   changed one, two images in one message, invalid image data

Exit status 1 if any check fails. The haystack is this repository's own source code.
"""
import argparse
import base64
import glob
import json
import os
import socket
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
failed = []


def check(name, cond, info=""):
    if not cond:
        failed.append(name)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {info}", flush=True)


class Client:
    def __init__(self, url):
        self.url = url.rstrip("/")

    def post(self, path, body=None, raw=None, timeout=900):
        data = raw if raw is not None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def chat(self, messages, max_tokens=40):
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "off"}
        t = time.time()
        st, txt = self.post("/v1/chat/completions", body)
        dt = time.time() - t
        if st != 200:
            return st, txt, 0, 0, dt
        r = json.loads(txt)
        u = r["usage"]
        cached = u.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        return st, r["choices"][0]["message"]["content"], u["prompt_tokens"], cached, dt


def source_text(n_chars):
    files = sorted(glob.glob(os.path.join(ROOT, "cpp/src/*.cpp")) + glob.glob(os.path.join(ROOT, "cpp/src/*.h")) +
                   [os.path.join(ROOT, "metal/kernels.metal")])
    text = ""
    while len(text) < n_chars:
        for f in files:
            text += open(f, encoding="utf-8", errors="replace").read()
    return text[:n_chars]


def test_cache(c):
    print("== prefix cache")
    sys_msg = {"role": "system", "content": "You answer questions about this source code.\n\n" + source_text(16000)}
    q1 = [sys_msg, {"role": "user", "content": "What does IoPool do? One sentence."}]

    def step(name, msgs, want):
        st, txt, pt, cached, dt = c.chat(msgs)
        check(name, st == 200 and want(pt, cached), f"prompt {pt} cached {cached} {dt:.2f}s {txt[:50]!r}")
        return txt

    a1 = step("first turn (cold)", q1, lambda pt, ca: pt > 4000)
    hist = q1 + [{"role": "assistant", "content": a1}]
    q2 = hist + [{"role": "user", "content": "Which function allocates the KV cache?"}]
    q3 = hist + [{"role": "user", "content": "What is gemm_tc? One sentence."}]
    near = lambda pt, ca: ca >= pt - 64
    step("follow-up turn reuses the conversation", q2, near)
    step("edited last message reuses all before it", q3, near)
    step("exact regenerate is a full hit", q3, lambda pt, ca: ca == pt)
    step("back to the earlier branch", q2, near)
    st, txt, pt, cached, dt = c.chat([{"role": "user", "content": "Write a 3-word title for: weather chat"}], 16)
    check("short unrelated request", st == 200, f"prompt {pt} cached {cached} {dt:.2f}s")
    step("conversation survives the side request (cache lanes)", q2, near)


def test_robustness(c):
    print("== robustness")
    res = [None] * 4

    def worker(i):
        res[i] = c.chat([{"role": "user", "content": f"Count from {i} to {i + 5}, numbers only."}], 24)

    th = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    t = time.time()
    for x in th:
        x.start()
    for x in th:
        x.join()
    check("4 concurrent requests (served one at a time)", all(r and r[0] == 200 for r in res), f"{time.time() - t:.1f}s")

    u = urllib.parse.urlparse(c.url)
    s = socket.create_connection((u.hostname, u.port or 80))
    body = json.dumps({"messages": [{"role": "user", "content": "Write a long story about a fox."}],
                       "max_tokens": 2000, "stream": True, "temperature": 0, "reasoning_effort": "off"}).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
              b"Content-Length: %d\r\n\r\n" % len(body) + body)
    got = b""
    while got.count(b"data:") < 10:
        chunk = s.recv(4096)
        if not chunk:
            break
        got += chunk
    s.close()
    t = time.time()
    st = c.chat([{"role": "user", "content": "Say OK."}], 8)[0]
    dt = time.time() - t
    check("client disconnect stops the generation", st == 200 and dt < 10, f"next request served in {dt:.1f}s")

    st, txt = c.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "word " * 200000}], "max_tokens": 8})
    check("over-long prompt -> 400", st == 400, txt[:90])
    check("malformed JSON -> 400", c.post("/v1/chat/completions", raw=b"{not json")[0] == 400)
    check("invalid messages -> 400", c.post("/v1/chat/completions", {"messages": "x"})[0] == 400)
    check("invalid token id -> 400", c.post("/v1/completions", {"prompt": [1, 2, 999999999]})[0] == 400)
    with urllib.request.urlopen(c.url + "/health") as r:
        check("healthy afterwards", r.status == 200)


def png(w, h, pix):
    """RGB PNG from pix(x, y) -> (r, g, b) (standard library only)"""
    raw = b"".join(b"\0" + bytes(v for x in range(w) for v in pix(x, y)) for y in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def shapes(left, right):
    """white 480x288 canvas: a filled circle on the left and a filled square on the right"""
    def pix(x, y):
        if (x - 120) ** 2 + (y - 144) ** 2 < 80 ** 2:
            return left
        if 280 <= x < 440 and 64 <= y < 224:
            return right
        return (255, 255, 255)
    return "data:image/png;base64," + base64.b64encode(png(480, 288, pix)).decode()


def test_vision(c):
    print("== vision")
    red, blue, green = (220, 30, 30), (30, 60, 220), (30, 170, 60)
    q = "Answer in one line: what color is the circle on the left, and what color is the square on the right?"
    img = lambda url: {"type": "image_url", "image_url": {"url": url}}
    m1 = [{"role": "user", "content": [img(shapes(red, blue)), {"type": "text", "text": q}]}]
    st, txt, pt, cached, dt = c.chat(m1, 30)
    low = txt.lower()
    check("describes the image (red left, blue right)", st == 200 and low.find("red") >= 0 and
          low.find("blue") > low.find("red"), f"prompt {pt} {dt:.2f}s {txt[:70]!r}")
    st, txt, pt2, cached, dt = c.chat(m1, 30)
    check("re-sent image is a prefix-cache hit", st == 200 and cached == pt2, f"prompt {pt2} cached {cached} {dt:.2f}s")
    m2 = [{"role": "user", "content": [img(shapes(blue, green)), {"type": "text", "text": q}]}]
    st, txt, pt3, cached, dt = c.chat(m2, 30)
    low = txt.lower()
    check("changed image is not reused from the cache", st == 200 and cached < 32, f"prompt {pt3} cached {cached}")
    check("answers about the new image (blue left, green right)", st == 200 and low.find("blue") >= 0 and
          low.find("green") > low.find("blue"), repr(txt[:70]))
    m3 = [{"role": "user", "content": [{"type": "text", "text": "Image A:"}, img(shapes(red, blue)),
                                       {"type": "text", "text": "Image B:"}, img(shapes(green, green)),
                                       {"type": "text", "text": "In which image is the square green? Answer A or B."}]}]
    st, txt, pt4, cached, dt = c.chat(m3, 10)
    check("two images in one message", st == 200 and "B" in txt and "A" not in txt.replace("Answer", ""),
          f"prompt {pt4} cached {cached} {txt[:40]!r}")
    bad = [{"role": "user", "content": [img("data:image/png;base64,bm90IGFuIGltYWdl"), {"type": "text", "text": "hi"}]}]
    st, txt = c.post("/v1/chat/completions", {"messages": bad, "max_tokens": 4})
    check("invalid image data -> 400", st == 400, txt[:90])


def test_needle(c):
    print("== needle in a haystack")
    hay = source_text(118000)
    facts = [(0.1, "The vault code for the Osaka lab is 7291-KESTREL.", "What is the vault code for the Osaka lab?",
              lambda a: "7291-KESTREL" in a),
             (0.5, "The project mascot is a teal axolotl named Bruno.", "What is the project mascot and its name?",
              lambda a: "Bruno" in a and "axolotl" in a.lower()),
             (0.9, "The backup server lives in rack 14B.", "Which rack holds the backup server?", lambda a: "14B" in a)]
    for depth, fact, _, _ in sorted(facts, reverse=True):
        i = hay.find("\n", int(len(hay) * depth)) + 1
        hay = hay[:i] + fact + "\n" + hay[i:]
    qs = "\n".join(f"{k + 1}. {f[2]}" for k, f in enumerate(facts))
    msgs = [{"role": "user", "content": "Read this text carefully.\n\n" + hay + "\n\nAnswer each question in one short line:\n" + qs}]
    st, txt, pt, cached, dt = c.chat(msgs, 80)
    check("server answered", st == 200, f"prompt {pt} tokens, {dt:.1f}s")
    for depth, fact, q, ok in facts:
        check(f"fact at {int(depth * 100)}% depth", st == 200 and ok(txt))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--needle", action="store_true", help="also run the long-context needle test")
    ap.add_argument("--vision", action="store_true", help="also run the image-input tests")
    ap.add_argument("--only", choices=["vision", "needle"], help="run only this group")
    a = ap.parse_args()
    c = Client(a.url)
    if not a.only:
        test_cache(c)
        test_robustness(c)
    if a.needle or a.only == "needle":
        test_needle(c)
    if a.vision or a.only == "vision":
        test_vision(c)
    print(f"\n{'ALL PASS' if not failed else 'FAILED: ' + ', '.join(failed)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
