"""Command-line side of the Claude Code bridge (agents/claude_code.py).

  python3 cc_play.py wait [--system] [--port 8765]   block until it's Claude's decision, print the prompt
  python3 cc_play.py reply <id> '<json reply>'      answer prompt <id>
"""
import json
import sys
import urllib.request

port = 8765
args = sys.argv[1:]
if "--port" in args:
    i = args.index("--port")
    port = int(args[i + 1])
    del args[i:i + 2]
base = f"http://127.0.0.1:{port}"

if not args or args[0] not in ("wait", "reply"):
    sys.exit(__doc__)

if args[0] == "wait":
    system = "--system" in args
    while True:
        url = f"{base}/wait?timeout=60" + ("&system=1" if system else "")
        with urllib.request.urlopen(url, timeout=90) as r:
            data = json.load(r)
        if data.get("game_over"):
            print("GAME OVER")
            break
        if data.get("eliminated"):
            print("ELIMINATED (the game goes on without you)")
            break
        if data["id"] is not None:
            if system:
                print("=== SYSTEM ===\n" + data.get("system", "") + "\n")
            for m in data["messages"]:
                print(f"=== {m['role'].upper()} ===\n{m['content']}\n")
            print(f"=== PROMPT ID {data['id']} ===")
            break
else:
    if len(args) != 3:
        sys.exit(__doc__)
    req = urllib.request.Request(f"{base}/reply", data=json.dumps({"id": int(args[1]), "content": args[2]}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        print(r.read().decode())
