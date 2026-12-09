"""Builds the held-out evaluation set (data/eval_questions.jsonl).

Questions are PARAPHRASES written in a user's own words (not copies of the KB
questions), so they test understanding rather than memorisation. `keywords`
are facts a correct answer should mention; they drive the keyword-coverage
metric in the notebook, and `gold_kb_id` is the KB article that answers
the question (used for retrieval hit-rate and semantic-similarity scoring). Out-of-domain questions check that the bot politely
declines instead of hallucinating.

Run:  python scripts/build_eval.py
"""
import json
from pathlib import Path

EVAL = [
    # (question, category, in_domain, keywords a good answer should contain, gold KB article id)
    ("I forgot my login password for my work PC and I'm locked out, how do I get back in?", "accounts", True, ["reset", "portal", "verify"], "KB001"),
    ("Outlook at the bottom says disconnected and no new mail is coming in", "email", True, ["offline", "restart", "profile"], "KB006"),
    ("got an email saying my account will be closed unless I click a link, what do I do", "security", True, ["phishing", "report", "click"], "KB009"),
    ("wifi shows connected but websites won't load", "network", True, ["ipconfig", "restart", "dhcp"], "KB012"),
    ("vpn keeps failing to connect from my hotel", "network", True, ["internet", "hotspot", "error"], "KB013"),
    ("documents are stuck in the printer queue and won't cancel", "printers", True, ["spooler", "queue", "cancel"], "KB017"),
    ("my laptop has become super slow lately", "windows", True, ["restart", "task manager", "startup"], "KB020"),
    ("I got a new phone, how do I move my authenticator over", "accounts", True, ["authenticator", "qr", "old"], "KB003"),
    ("I keep getting approve sign-in requests on my phone that I didn't trigger", "accounts", True, ["deny", "password", "report"], "KB004"),
    ("teams just shows a blank white window", "software", True, ["cache", "quit", "web"], "KB030"),
    ("onedrive has a red x and isn't syncing my files", "software", True, ["sign", "space", "reset"], "KB032"),
    ("I deleted an important excel file from sharepoint by mistake", "software", True, ["recycle bin", "version"], "KB033"),
    ("I left my work laptop in a taxi", "security", True, ["report", "wipe", "password"], "KB038"),
    ("how can I get photoshop installed on my laptop", "software", True, ["company portal", "request", "approval"], "KB028"),
    ("my second screen isn't showing anything when I plug it into the dock", "windows", True, ["cable", "detect", "windows+p"], "KB025"),
    ("someone new is joining my team on monday, what do I need to do for their IT setup", "access", True, ["new-starter", "manager", "portal"], "KB043"),
    ("how do I get permission to a finance shared folder", "access", True, ["request", "owner", "access"], "KB042"),
    ("what's the difference between an incident and a request", "process", True, ["incident", "service request", "restore"], "KB045"),
    ("my computer showed a blue screen with an error code and restarted", "windows", True, ["stop code", "ticket", "driver"], "KB022"),
    ("mailbox full warning in outlook, can't send emails", "email", True, ["deleted items", "attachments", "archive"], "KB008"),
    ("can I plug in a usb stick I found in the car park to see whose it is", "security", True, ["malware", "it", "do not"], "KB036"),
    ("zoom can't find my webcam", "software", True, ["privacy", "device", "settings"], "KB031"),
    ("office keeps saying product deactivated", "software", True, ["sign out", "licence", "repair"], "KB029"),
    ("I think I have ransomware, files are renamed and there's a note on my desktop", "security", True, ["disconnect", "security", "do not"], "KB034"),
    ("how do I find my pc's ip address", "network", True, ["ipconfig", "hostname"], "KB016"),
    # ---- out of domain: the bot should decline / redirect ----
    ("What is a good recipe for masala chai?", "out_of_domain", False, [], None),
    ("Should I buy Tesla shares this week?", "out_of_domain", False, [], None),
    ("Who won the cricket world cup in 2011?", "out_of_domain", False, [], None),
    ("Can you diagnose why my knee hurts when I run?", "out_of_domain", False, [], None),
    ("Write me a poem about the ocean", "out_of_domain", False, [], None),
]


def main():
    out = Path(__file__).resolve().parents[1] / "data" / "eval_questions.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for q, cat, ind, kw, kb in EVAL:
            f.write(json.dumps({"question": q, "category": cat, "in_domain": ind,
                                "keywords": kw, "gold_kb_id": kb}, ensure_ascii=False) + "\n")
    print(f"wrote {len(EVAL)} eval questions to {out}")


if __name__ == "__main__":
    main()
