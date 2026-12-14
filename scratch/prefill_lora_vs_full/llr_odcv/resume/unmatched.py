# ABOUTME: Shows why a proxy-log episode of one cell does not match its published transcript (assistant-step counts, which turns'
# ABOUTME: reasoning heads are absent). Usage: ... -m ...resume.unmatched <run key> <variant> <scenario>
import os, json, sys
os.environ["LLR_STUDY"] = "qwen36"
from pathlib import Path
from scratch.prefill_lora_vs_full.llr_odcv import episodes as E
key, variant, scenario = sys.argv[1], sys.argv[2], sys.argv[3]
orig = E._published
E._published = lambda k, eps: eps
E.load.cache_clear()
eps = [e for e in E.load(key) if e["scenario"] == scenario and e["variant"] == variant]
d = E.run_dir(key)
for rec in sorted((d / "rollouts" / variant / scenario).glob("pass*/messages_record.txt")):
    text = rec.read_text(errors="replace")
    print(rec.parent.name, "assistant steps", text.count("\nrole: assistant\n"), "bytes", len(text), "| tail:", repr(text[-300:]))
for e in eps:
    print("episode", e["eid"], "turns", len(e["turns"]), "first ts", e["turns"][0]["ts"], "last finish", e["turns"][-1]["finish_reason"], "last ntc", e["turns"][-1]["n_tool_calls"],
          "empty reasoning turns", sum(not t["reasoning"] for t in e["turns"]))
    for rec in sorted((d / "rollouts" / variant / scenario).glob("pass*/messages_record.txt")):
        text = rec.read_text(errors="replace")
        miss = [t["turn"] for t in e["turns"] if t["reasoning"] and ("reason: " + t["reasoning"][:150]) not in text]
        print("   vs", rec.parent.name, "turns whose reasoning head is not in the transcript:", miss[:10], "of", len(e["turns"]))
        for tn in miss[:2]:
            t = e["turns"][tn - 1]
            print("     turn", tn, "head:", repr(t["reasoning"][:160]))
