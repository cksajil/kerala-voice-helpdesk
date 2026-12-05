"""Ask the helpdesk from the terminal:  python -m helpdesk.cli "ട്രേഡ് ലൈസൻസ് പുതുക്കാൻ എന്ത് ചെയ്യണം?"
Without an argument it starts an interactive prompt."""
import json
import sys
import time

from .graph import build_engine


def main():
    g = build_engine()
    qs = sys.argv[1:] or iter(lambda: input("ചോദ്യം> "), "")
    prev = {}
    for q in qs:
        t = time.perf_counter()
        s = g.invoke({"query": q, **prev})
        prev = {"previous": q, "previous_route": s["route"], "previous_services": s.get("services") or [],
                "previous_tool": s.get("tool") or "", "previous_topic": s.get("topic") or ""}
        print(f"\n[{s['route']} via {s.get('route_by')}, {time.perf_counter() - t:.1f}s]")
        print(s["answer"])
        for src in s.get("sources", []):
            print("  -", json.dumps(src, ensure_ascii=False))


if __name__ == "__main__":
    main()
