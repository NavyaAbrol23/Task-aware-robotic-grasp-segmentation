"""Turn a task sentence into (action, object). Rule based, no model needed."""
import re
from dataclasses import dataclass

# Verb phrases per action; longer phrases are listed first so they match first
ACTION_VERBS = {
    "pick": ["pick up", "pickup", "hand me", "hand over", "give me", "pass me",
             "pick", "grab", "grasp", "lift", "hold", "take", "pass"],
    "pour": ["pour", "drink"],
    "clean": ["clean", "wash", "wipe", "scrub", "rinse"],
    "cut": ["cut", "slice", "chop"],
    "use": ["use"],
}

SURFACES = r"(table|desk|floor|shelf|counter|bench|tray|drawer|ground)"
FILLER = {"the", "a", "an", "my", "this", "that", "some", "up", "me", "please", "it"}


@dataclass
class Task:
    text: str
    action: str
    obj: str  # empty string if no object could be found


def _find_action(sentence):
    """Return (action, text after the earliest verb). Unknown verb -> ('pick', sentence)."""
    best = None
    for action, verbs in ACTION_VERBS.items():
        for verb in verbs:
            match = re.search(rf"\b{verb}\b", sentence)
            if match and (best is None or match.start() < best[1].start()):
                best = (action, match)
    if best is None:
        return "pick", sentence
    return best[0], sentence[best[1].end():].strip()


def _object_phrase(action, rest):
    # Drop locations such as "from the table"
    rest = re.sub(rf"\b(from|on|off|in) (the |a |my )?{SURFACES}\b.*", "", rest).strip()

    if action == "pour":
        rest = re.sub(r"\binto\b.*?(?=\b(from|out of|with|using)\b|$)", "", rest)
        source = re.search(r"\b(from|out of|with|using)\b(.*)", rest)
        if source:
            rest = source.group(2)
    elif action in ("cut", "use"):
        tool = re.search(r"\b(with|using)\b(.*)", rest)  # the tool is what we grasp
        rest = tool.group(2) if tool else rest
        rest = re.split(r"\b(to|for)\b", rest)[0]
    elif action == "clean":
        part = re.match(r"(the )?(inside|interior|rim|outside) of (.*)", rest)
        rest = part.group(3) if part else rest
        rest = re.sub(r"^(with|using)\b", "", rest)
        rest = re.split(r"\b(with|using)\b", rest)[0]
    else:  # pick: "pick up the mug by the handle" -> mug
        rest = re.split(r"\b(by|with|using|and|to)\b", rest)[0]

    return " ".join(w for w in rest.split() if w not in FILLER)


def parse_task(text):
    sentence = re.sub(r"[^a-z0-9\- ]+", " ", (text or "").lower())
    sentence = " ".join(sentence.split())
    action, rest = _find_action(sentence)
    obj = " ".join(_object_phrase(action, rest).split()[:5])  # OWL-ViT text is short
    return Task(text=text, action=action, obj=obj)
