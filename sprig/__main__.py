import argparse, json
from .agent import ask
p = argparse.ArgumentParser(prog="sprig", description="Ask Sprig a question about a table.")
p.add_argument("file"); p.add_argument("question")
p.add_argument("--engine", choices=["tabpfn", "lgbm"], default="tabpfn", help="lgbm is a free offline stand-in for testing")
p.add_argument("--max-train", type=int, default=None, help="cap training rows to bound TabPFN credits")
p.add_argument("--budget", type=int, default=60_000, help="stop before a TabPFN-4 run that would cost more credits than this (quote is free)")
p.add_argument("--json", action="store_true")
a = p.parse_args()
t = ask(a.file, a.question, engine=a.engine, max_train=a.max_train, budget=a.budget, log=(lambda *x: None) if a.json else print)
print(json.dumps(t, default=str, indent=1) if a.json else "\nSprig: " + t["answer"])
