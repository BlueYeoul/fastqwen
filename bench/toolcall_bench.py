#!/usr/bin/env python3
"""Tool-calling bench for an OpenAI-compatible server (fastqwen serve).

Scenario: an agent loop that needs exactly 3 * N consecutive tool calls (default N = 10 -> 30 calls), each
depending on the previous result, with thinking off:

    for each city (a chain: every weather result names the next city):
        get_weather(city)                         -> {"temp_c": ..., "next_city": ...}
        convert_temperature(value, "C", "F")      -> {"value": ...}
        record_reading(city, temp_f)              -> {"ok": true, "recorded": n}
    final answer: the hottest city

Every call is checked against the expected (name, arguments) sequence; the mock tools still execute whatever
is asked, so the model can recover from a mistake. Reports per-call latency / tokens / prefix-cache hits and a
pass/fail summary. Standard library only.

    python3 bench/toolcall_bench.py --url http://127.0.0.1:8080 [--runs 3] [--temperature 0] [--cities 10]
"""
import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request

CITY_POOL = ["Seoul", "Busan", "Tokyo", "Osaka", "Taipei", "Hanoi", "Bangkok", "Manila", "Jakarta", "Singapore",
             "Sydney", "Auckland", "Delhi", "Dubai", "Cairo", "Nairobi", "Lagos", "Madrid", "Paris", "Berlin",
             "Oslo", "Reykjavik", "London", "Lisbon", "Toronto", "Chicago", "Denver", "Lima", "Santiago", "Havana"]

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current temperature (Celsius) of a city and the next city on the inspection route.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                       "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "convert_temperature",
        "description": "Convert a temperature between units. Returns the converted value rounded to 1 decimal.",
        "parameters": {"type": "object", "properties": {
            "value": {"type": "number"},
            "from_unit": {"type": "string", "enum": ["C", "F"]},
            "to_unit": {"type": "string", "enum": ["C", "F"]}},
            "required": ["value", "from_unit", "to_unit"]}}},
    {"type": "function", "function": {
        "name": "record_reading",
        "description": "Record the Fahrenheit temperature of a city in the inspection log.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "temp_f": {"type": "number"}},
            "required": ["city", "temp_f"]}}},
]

SYSTEM = (
    "You are a weather-inspection agent. Work strictly step by step and call exactly one tool per turn.\n"
    "For every city on the route:\n"
    "1. call get_weather(city)\n"
    "2. call convert_temperature with the Celsius value, from_unit \"C\", to_unit \"F\"\n"
    "3. call record_reading(city, temp_f) with the converted value\n"
    "Then continue with the next_city returned by get_weather. When next_city is null, stop calling tools and "
    "answer with the hottest city and its Fahrenheit temperature.")


class Scenario:
    def __init__(self, n_cities, seed):
        rng = random.Random(seed)
        self.cities = rng.sample(CITY_POOL, n_cities)
        self.temp_c = {c: round(rng.uniform(-15, 40), 1) for c in self.cities}
        self.next = {c: (self.cities[i + 1] if i + 1 < n_cities else None) for i, c in enumerate(self.cities)}
        self.expected = []
        for c in self.cities:
            f = c_to_f(self.temp_c[c])
            self.expected += [("get_weather", {"city": c}),
                              ("convert_temperature", {"value": self.temp_c[c], "from_unit": "C", "to_unit": "F"}),
                              ("record_reading", {"city": c, "temp_f": f})]
        self.hottest = max(self.cities, key=lambda c: self.temp_c[c])
        self.log = []

    # mock tools: execute whatever is asked
    def execute(self, name, args):
        if name == "get_weather":
            city = str(args.get("city", ""))
            key = next((c for c in self.cities if c.lower() == city.strip().lower()), None)
            if key is None:
                return {"error": f"unknown city: {city}"}
            return {"city": key, "temp_c": self.temp_c[key], "next_city": self.next[key]}
        if name == "convert_temperature":
            try:
                v = float(args.get("value"))
            except (TypeError, ValueError):
                return {"error": "value must be a number"}
            fu, tu = str(args.get("from_unit", "")).upper()[:1], str(args.get("to_unit", "")).upper()[:1]
            if fu == tu:
                return {"value": round(v, 1)}
            if fu == "C" and tu == "F":
                return {"value": c_to_f(v)}
            if fu == "F" and tu == "C":
                return {"value": round((v - 32) * 5 / 9, 1)}
            return {"error": "units must be C or F"}
        if name == "record_reading":
            self.log.append((args.get("city"), args.get("temp_f")))
            return {"ok": True, "recorded": len(self.log)}
        return {"error": f"unknown tool: {name}"}


def c_to_f(c):
    return round(c * 9 / 5 + 32, 1)


def args_match(exp, got):
    for k, v in exp.items():
        if k not in got:
            return False
        g = got[k]
        if isinstance(v, float):
            try:
                if abs(float(g) - v) > 0.051:
                    return False
            except (TypeError, ValueError):
                return False
        elif str(g).strip().lower() != str(v).lower():
            return False
    return True


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        j = json.load(r)
    return j, time.time() - t0


def run_once(a, seed, verbose):
    sc = Scenario(a.cities, seed)
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Start the inspection route at {sc.cities[0]}."}]
    k = 0  # index into the expected call sequence
    calls, turns, deviations = [], [], []
    final, finish = None, None
    t_start = time.time()
    for turn in range(a.max_turns):
        body = {"model": a.model, "messages": msgs, "tools": TOOLS, "reasoning_effort": "off",
                "temperature": a.temperature, "max_tokens": a.max_tokens, "seed": seed + turn}
        spec = {}
        if a.draft_max is not None:
            spec["n_max"] = a.draft_max
        if a.draft_p_min is not None:
            spec["p_min"] = a.draft_p_min
        if spec:
            body["speculative"] = spec
        try:
            j, wall = post(a.url.rstrip("/") + "/v1/chat/completions", body, a.timeout)
        except urllib.error.HTTPError as e:
            finish = f"http {e.code}: {e.read().decode(errors='replace')[:200]}"
            break
        ch = j["choices"][0]
        msg, tm, us = ch["message"], j.get("timings", {}), j.get("usage", {})
        tcs = msg.get("tool_calls") or []
        rec = {"turn": turn, "wall_ms": wall * 1e3, "prompt_tokens": us.get("prompt_tokens", 0),
               "cached_tokens": us.get("prompt_tokens_details", {}).get("cached_tokens", 0),
               "prompt_ms": tm.get("prompt_ms", 0), "gen_tokens": us.get("completion_tokens", 0),
               "gen_ms": tm.get("predicted_ms", 0), "draft_n": tm.get("draft_n", 0),
               "draft_acc": tm.get("draft_n_accepted", 0), "draft_steps": tm.get("draft_steps", 0),
               "n_calls": len(tcs), "finish": ch["finish_reason"]}
        turns.append(rec)
        if not tcs:
            final, finish = msg.get("content") or "", ch["finish_reason"]
            if verbose:
                print(f"  [{turn:2d}] final: {final[:120]!r}")
            break
        msgs.append({"role": "assistant", "content": msg.get("content"), "tool_calls": tcs})
        for tc in tcs:
            name = tc["function"]["name"]
            raw = tc["function"]["arguments"]
            try:
                args = json.loads(raw)
                valid = isinstance(args, dict)
            except json.JSONDecodeError:
                args, valid = {}, False
            exp = sc.expected[k] if k < len(sc.expected) else None
            ok = valid and exp is not None and name == exp[0] and args_match(exp[1], args)
            if ok:
                k += 1
            else:
                why = "invalid_json" if not valid else "extra_call" if exp is None else \
                      "wrong_tool" if name != exp[0] else "wrong_args"
                deviations.append({"turn": turn, "call": len(calls), "why": why, "name": name, "args": raw,
                                   "expected": exp})
            result = sc.execute(name, args) if valid else {"error": "arguments are not valid JSON"}
            calls.append({"turn": turn, "name": name, "args": raw, "ok": ok, "result": result})
            msgs.append({"role": "tool", "tool_call_id": tc.get("id"), "content": json.dumps(result)})
            if verbose:
                mark = "ok " if ok else "BAD"
                print(f"  [{turn:2d}] {mark} {name}({raw})  -> {json.dumps(result)}"
                      f"   | prompt {rec['prompt_tokens']} (cached {rec['cached_tokens']}) {rec['prompt_ms']:.0f} ms,"
                      f" gen {rec['gen_tokens']} tok {rec['gen_ms']:.0f} ms")
    else:
        finish = "max_turns"
    total = time.time() - t_start
    final_ok = final is not None and sc.hottest.lower() in final.lower()
    n_exp = len(sc.expected)
    passed = k == n_exp and len(calls) == n_exp and final_ok
    return {"seed": seed, "cities": sc.cities, "hottest": sc.hottest, "expected_calls": n_exp,
            "correct_calls": k, "total_calls": len(calls), "deviations": deviations, "final": final,
            "final_ok": final_ok, "finish": finish, "passed": passed, "wall_s": total, "turns": turns,
            "calls": calls}


def summarize(r):
    t = r["turns"]
    pt = sum(x["prompt_tokens"] for x in t)
    ct = sum(x["cached_tokens"] for x in t)
    pms = sum(x["prompt_ms"] for x in t)
    gt = sum(x["gen_tokens"] for x in t)
    gms = sum(x["gen_ms"] for x in t)
    dn = sum(x["draft_n"] for x in t)
    da = sum(x["draft_acc"] for x in t)
    ds = sum(x.get("draft_steps", 0) for x in t)
    walls = sorted(x["wall_ms"] for x in t)
    return {
        "turns": len(t), "prompt_tokens_total": pt, "cached_tokens_total": ct,
        "cache_hit": ct / pt if pt else 0, "new_prompt_tokens": pt - ct,
        "prompt_tok_s": (pt - ct) / (pms / 1e3) if pms else 0, "gen_tokens": gt,
        "gen_tok_s": gt / (gms / 1e3) if gms else 0, "draft_accept": da / dn if dn else None,
        "tokens_per_step": gt / ds if ds else None,
        "turn_ms_mean": sum(walls) / len(walls) if walls else 0,
        "turn_ms_p50": walls[len(walls) // 2] if walls else 0,
        "turn_ms_max": walls[-1] if walls else 0, "final_context": t[-1]["prompt_tokens"] if t else 0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="fastqwen")
    ap.add_argument("--cities", type=int, default=10, help="3 tool calls per city (default 10 -> 30 calls)")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=512, help="per turn")
    ap.add_argument("--max-turns", type=int, default=0, help="default: 2x the expected calls + 5")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--draft-max", type=int, default=None, help="per-request MTP draft depth (0 = off; server default)")
    ap.add_argument("--draft-p-min", type=float, default=None, help="per-request draft confidence threshold")
    ap.add_argument("--out", default="", help="write the full JSON report here")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args()
    a.max_turns = a.max_turns or 6 * a.cities + 5
    try:
        with urllib.request.urlopen(a.url.rstrip("/") + "/v1/models", timeout=10) as r:
            info = json.load(r)["data"][0]
        print(f"server: {info['id']}  {info.get('meta', {})}")
    except Exception as e:
        print(f"cannot reach {a.url}: {e}", file=sys.stderr)
        return 2
    print(f"scenario: {a.cities} cities -> {3 * a.cities} chained tool calls, thinking off, "
          f"temperature {a.temperature}, runs {a.runs}, draft_max {a.draft_max if a.draft_max is not None else 'server'}"
          f", p_min {a.draft_p_min if a.draft_p_min is not None else 'server'}\n")
    results = []
    for i in range(a.runs):
        seed = a.seed + i
        print(f"run {i + 1}/{a.runs} (seed {seed})")
        r = run_once(a, seed, not a.quiet)
        r["summary"] = summarize(r)
        results.append(r)
        s = r["summary"]
        da = f"{s['draft_accept'] * 100:.0f}%" if s["draft_accept"] is not None else "-"
        print(f"  => {'PASS' if r['passed'] else 'FAIL'}: correct calls {r['correct_calls']}/{r['expected_calls']}"
              f" (total {r['total_calls']}, deviations {len(r['deviations'])}), final answer "
              f"{'ok' if r['final_ok'] else 'WRONG'} (hottest {r['hottest']}), finish {r['finish']}")
        print(f"     {r['wall_s']:.1f}s for {s['turns']} turns | turn mean {s['turn_ms_mean']:.0f} ms, "
              f"p50 {s['turn_ms_p50']:.0f}, max {s['turn_ms_max']:.0f} | context {s['final_context']} tok, "
              f"prefix cache {s['cache_hit'] * 100:.1f}% | prompt {s['new_prompt_tokens']} new tok "
              f"{s['prompt_tok_s']:.0f} tok/s | gen {s['gen_tokens']} tok {s['gen_tok_s']:.1f} tok/s, "
              f"draft accept {da}" + (f", {s['tokens_per_step']:.2f} tok/step" if s["tokens_per_step"] else ""))
        for d in r["deviations"][:10]:
            print(f"     deviation @turn {d['turn']}: {d['why']} {d['name']}({d['args']}) expected {d['expected']}")
        print()
    n_pass = sum(r["passed"] for r in results)
    calls_ok = sum(r["correct_calls"] for r in results)
    calls_exp = sum(r["expected_calls"] for r in results)
    print(f"TOTAL: {n_pass}/{len(results)} runs passed, {calls_ok}/{calls_exp} expected calls correct, "
          f"{sum(len(r['deviations']) for r in results)} deviations, "
          f"mean run time {sum(r['wall_s'] for r in results) / len(results):.1f}s")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"args": vars(a), "results": results}, f, ensure_ascii=False, indent=1)
        print(f"report: {a.out}")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
