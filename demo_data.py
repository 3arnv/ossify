import json
import random

SYSTEM = "Label the support ticket as billing, bug, refund or account. Reply with the label only."
PARTS = {
    "billing": ["charged twice", "invoice is wrong", "update my card", "price went up", "need a receipt", "payment declined"],
    "bug": ["app crashes", "page won't load", "button does nothing", "getting an error", "upload is stuck", "screen goes blank"],
    "refund": ["want my money back", "cancel and refund", "refund the last order", "return this purchase", "not what i paid for", "reverse the charge"],
    "account": ["can't log in", "reset my password", "change my email", "delete my profile", "locked out", "add a teammate"],
}
OPEN = ["hi", "hello", "hey team", "urgent", "quick one", "so", "ugh", ""]
END = ["please help", "thanks", "since monday", "again", "on my phone", "for our company", "asap", "can you check", ""]
EXTRA = ["", "i tried twice", "my boss is asking", "this started today", "i use the pro plan", "on the web version"]


def rows(count=1500):
    pick, made = random.Random(1), []
    for _ in range(count):
        label = pick.choice(list(PARTS))
        words = [pick.choice(OPEN), pick.choice(PARTS[label]), pick.choice(EXTRA), pick.choice(END)]
        if pick.random() < 0.15:
            words.insert(2, "also " + pick.choice(PARTS[pick.choice(list(PARTS))]))
        made.append({"system": SYSTEM, "input": " ".join(w for w in words if w), "output": label})
    return made


if __name__ == "__main__":
    for row in rows():
        print(json.dumps(row))
