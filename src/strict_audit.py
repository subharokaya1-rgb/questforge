"""Strict audit of generated quests against the synthesiser's own world rules.

For every quest, each field is matched against the template patterns in
templates.json to recover its slot values (item, location, NPC, creature,
faction). Slot values are then checked the way synthesiser.py builds valid
quests:

  hallucinated  - slot value is not the name of any world entity
  wrong_type    - slot value is a real entity, but of the wrong kind
                  (e.g. a location in an item slot)
  relational    - real entities of the right kind, but the relation the
                  synthesiser enforces is broken (creature not haunting the
                  location, item not from that location, destination NPC not
                  at that location, giver role/faction outside the template)
  spliced       - the fields come from different templates
  unparsed      - a field matches no template pattern (novel phrasing);
                  capitalised phrases in it are still checked for existence

Added after the main experiment, when testing the demo showed the validator
accepting quests that break the world model (e.g. the invented item "Frost
Core"). Checked first on the 544 training quests, which all pass.

Run from the repository root:
    python src/strict_audit.py data/world.json data/templates.json \
        data/generated/train.jsonl results/raw/condition_b.jsonl \
        results/raw/condition_c.jsonl --csv results/audit/strict_audit.csv
"""
import json
import re
import sys
from collections import Counter, defaultdict

FIELDS = ("title", "goal", "obstacle", "reward")
STOP = {"The", "A", "An", "Find", "Slay", "Carry", "Bring", "Escort", "Watch",
        "Spend", "Keep", "Gather", "Retrieve", "Search", "Track", "Discover",
        "Drive", "Guard", "Agents", "No", "Who", "Safe", "Passage", "Missing",
        "Lost", "Night", "Pale", "Light", "Peace", "Shipment", "Mercy", "Lights",
        "Over", "Trail", "Fields", "Bounty", "Handful", "Pouch", "Tally", "Week",
        "Moves", "Through", "Must", "Reach", "Goes", "Steel"}


def load_world(path):
    w = json.load(open(path, encoding="utf-8"))
    by_name = {}
    for kind in ("locations", "npcs", "items", "factions", "creatures"):
        for e in w[kind]:
            names = [e["name"]] + e.get("aliases", [])
            for n in names:
                by_name[n.lower()] = (kind, e)
                if n.lower().startswith("the "):
                    by_name[n.lower()[4:]] = (kind, e)
    return w, by_name


def template_regex(fmt):
    out, seen = "", set()
    for part in re.split(r"(\{\w+\})", fmt):
        m = re.fullmatch(r"\{(\w+)\}", part)
        if not m:
            out += re.escape(part)
            continue
        name = m.group(1)
        if name in seen:
            out += f"(?P={name})"
        elif name in ("count", "gold"):
            out += rf"(?P<{name}>\d+)"
        else:
            out += rf"(?P<{name}>.+?)"
        seen.add(name)
    return re.compile("^" + out + "$")


def build_patterns(templates):
    return {t["id"]: {f: template_regex(t[f]) for f in FIELDS} for t in templates}


class Auditor:
    def __init__(self, world_path, templates_path):
        self.world, self.by_name = load_world(world_path)
        self.templates = {t["id"]: t for t in json.load(open(templates_path))["templates"]}
        self.patterns = build_patterns(self.templates.values())
        w = self.world
        self.loc_by_id = {l["id"]: l for l in w["locations"]}
        self.npc_loc = {n["name"]: n["location_id"] for n in w["npcs"]}
        self.item_loc = {i["name"]: i["location_id"] for i in w["items"]}
        self.haunt = {c["name"]: c["haunts"] for c in w["creatures"]}
        self.loc_id_by_name = {l["name"]: l["id"] for l in w["locations"]}

    def lookup(self, value):
        v = value.strip().lower()
        hit = self.by_name.get(v)
        if hit is None and v.startswith("the "):
            hit = self.by_name.get(v[4:])
        return hit

    def match_fields(self, quest):
        """field -> list of (template_id, slots dict) that explain it."""
        out = {}
        for f in FIELDS:
            text = (quest.get(f) or "").strip()
            hits = []
            for tid, pats in self.patterns.items():
                m = pats[f].match(text)
                if m:
                    hits.append((tid, m.groupdict()))
            out[f] = hits
        return out

    def phrase_check(self, text):
        """Fallback for unparsed fields: capitalised multi-word phrases must exist."""
        bad = []
        for m in re.finditer(r"[A-Z][\w']*(?:\s+(?:of\s+(?:the\s+)?)?[A-Z][\w']*)*", text):
            phrase = re.sub(r"'s$", "", m.group(0))
            full = phrase.lower()
            if any(c in self.by_name for c in (full, full.rstrip("s"), full[4:] if full.startswith("the ") else "")):
                continue
            words = phrase.split()
            while words and words[0] in STOP:
                words = words[1:]
            if not words:
                continue
            core = " ".join(words)
            core = re.sub(r"'s$", "", core)
            cands = {core.lower(), core.lower().rstrip("s"), "the " + core.lower()}
            if not any(c in self.by_name for c in cands):
                if len(words) > 1 or core not in STOP:
                    bad.append(core)
        return bad

    def audit(self, quest):
        issues = defaultdict(list)
        matches = self.match_fields(quest)
        giver = (quest.get("giver") or "").strip()

        # Choose the template explaining the most fields.
        score = Counter()
        for f, hits in matches.items():
            for tid, _ in hits:
                score[tid] += 1
        best = score.most_common(1)[0][0] if score else None
        explained = [f for f in FIELDS if any(t == best for t, _ in matches[f])] if best else []
        unparsed = [f for f in FIELDS if not matches[f]]
        other = [f for f in FIELDS if matches[f] and f not in explained]
        if other:
            issues["spliced"].append(
                f"{best} + " + ", ".join(f"{f}<-{matches[f][0][0]}" for f in other))
        for f in unparsed:
            issues["unparsed"].append(f)
            for p in self.phrase_check(quest.get(f, "")):
                issues["hallucinated"].append(f"{p} ({f})")

        # Merge slot values from every parsed field (best template first).
        slots = defaultdict(set)
        slot_kind = {}
        for f in FIELDS:
            hits = matches[f]
            if not hits:
                continue
            tid, groups = next(((t, g) for t, g in hits if t == best), hits[0])
            tslots = self.templates[tid]["slots"]
            for name, val in groups.items():
                if name in ("count", "gold"):
                    continue
                slots[name].add(val.strip())
                spec = tslots.get(name, {"kind": "npc"})  # {giver} has npc spec
                slot_kind[name] = spec
        slots["giver"].add(giver)
        slot_kind.setdefault("giver", self.templates[best]["slots"]["giver"] if best else {"kind": "npc"})

        expected_kind = {"npc": "npcs", "item": "items", "creature": "creatures",
                         "location": "locations", "faction": "factions",
                         "location_of": "locations", "haunt_of": "locations",
                         "creature_at": "creatures", "hq_of": "locations"}
        resolved = {}
        for name, vals in slots.items():
            if len(vals) > 1:
                issues["relational"].append(f"{name} inconsistent across fields: {sorted(vals)}")
            for v in vals:
                hit = self.lookup(v)
                want = expected_kind[slot_kind[name]["kind"]]
                core = v[4:] if v.lower().startswith("the ") else v
                if hit is None and core[:1].islower():
                    issues["wrong_type"].append(f"'{v}' (a non-entity phrase) used as {name}")
                elif hit is None:
                    issues["hallucinated"].append(f"{v} (as {name})")
                elif hit[0] != want:
                    issues["wrong_type"].append(f"{v} is a {hit[0][:-1]}, used as {name}")
                else:
                    resolved[name] = hit[1]

        # Relations, exactly as synthesiser.py enforces them.
        if best:
            tslots = self.templates[best]["slots"]
            for name, spec in tslots.items():
                k = spec["kind"]
                if name not in resolved:
                    continue
                ent = resolved[name]
                if k == "npc":
                    for key in ("role", "faction_id", "location_id"):
                        if key in spec and ent.get(key) != spec[key]:
                            issues["relational"].append(f"{ent['name']} has wrong {key} for {best}")
                    if "role_any" in spec and ent.get("role") not in spec["role_any"]:
                        issues["relational"].append(f"{ent['name']} ({ent['role']}) not a valid giver for {best}")
                if k == "item":
                    if "item_type" in spec and ent["type"] != spec["item_type"]:
                        issues["relational"].append(f"{ent['name']} is a {ent['type']}, {best} needs {spec['item_type']}")
                    if "item_type_any" in spec and ent["type"] not in spec["item_type_any"]:
                        issues["relational"].append(f"{ent['name']} wrong item type for {best}")
                    if "id" in spec and ent["id"] != spec["id"]:
                        issues["relational"].append(f"{ent['name']} wrong item for {best}")
                if k == "creature":
                    if "threat" in spec and ent["threat"] != spec["threat"]:
                        issues["relational"].append(f"{ent['name']} wrong threat for {best}")
                    if "threat_any" in spec and ent["threat"] not in spec["threat_any"]:
                        issues["relational"].append(f"{ent['name']} wrong threat for {best}")
                src = resolved.get(spec.get("of"))
                if src is None:
                    continue
                if k == "location_of":
                    loc_id = src.get("location_id")
                    if ent["id"] != loc_id:
                        issues["relational"].append(f"{src['name']} is not at {ent['name']} (it is at {self.loc_by_id[loc_id]['name']})")
                elif k == "haunt_of":
                    if ent["id"] != src.get("haunts"):
                        issues["relational"].append(f"{src['name']} does not haunt {ent['name']}")
                elif k == "creature_at":
                    if ent.get("haunts") != src["id"]:
                        issues["relational"].append(f"{ent['name']} does not haunt {src['name']}")
                elif k == "hq_of":
                    if ent["id"] != src.get("hq_location_id"):
                        issues["relational"].append(f"{ent['name']} is not the HQ of {src['name']}")
            for name, spec in tslots.items():
                if spec.get("not_same_as") and name in resolved and spec["not_same_as"] in resolved:
                    if resolved[name]["id"] == resolved[spec["not_same_as"]]["id"]:
                        issues["relational"].append(f"{name} same as {spec['not_same_as']}")
        # Global rule every template obeys: a named creature haunts a named location.
        # Fields whose matched template names a creature in its fixed wording
        # (deliver_tolls: "Cutpurses work the crossing") are exempt.
        text = " ".join(quest.get(f, "") for f in FIELDS
                        if not any(re.search(r"[A-Z]\w+s\b", re.sub(r"\{\w+\}", "", self.templates[t][f]))
                                   for t, _ in matches[f]))
        full_text = " ".join(quest.get(f, "") for f in FIELDS)
        locs = {l["id"] for l in self.world["locations"] if l["name"] in full_text}
        if locs:
            for c in self.world["creatures"]:
                if re.search(re.escape(c["name"]) + r"s?\b", text) and c["haunts"] not in locs:
                    msg = f"{c['name']} does not haunt {self.loc_by_id[next(iter(locs))]['name'] if len(locs)==1 else 'any named location'}"
                    if not any(c["name"] in m and "haunt" in m for m in issues.get("relational", [])):
                        issues["relational"].append(msg)
        return best, dict(issues)


def main():
    args = sys.argv[1:]
    csv_path = None
    if "--csv" in args:
        i = args.index("--csv"); csv_path = args[i + 1]; del args[i:i + 2]
    a = Auditor(args[0], args[1])
    table = []
    for path in args[2:]:
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        print(f"\n##### {path}  (n={len(rows)})")
        counts = Counter()
        strict_ok = 0
        for r in rows:
            q = r.get("quest", r) or {}
            best, iss = a.audit(q)
            serious = {k: v for k, v in iss.items() if k in ("hallucinated", "wrong_type", "relational")}
            for k in iss:
                counts[k] += 1
            if not serious:
                strict_ok += 1
            if "valid" in r:
                table.append([r["condition"], r["index"], r["attempts"], q.get("title"), r["valid"],
                              not serious, "; ".join(iss.get("hallucinated", [])),
                              "; ".join(iss.get("wrong_type", [])), "; ".join(iss.get("relational", [])),
                              "yes" if (iss.get("spliced") or iss.get("unparsed")) else "no"])
                print(f"[{r['index']:>2}] validator={'PASS' if r['valid'] else 'FAIL'} "
                      f"strict={'PASS' if not serious else 'FAIL'} tpl={best} | {q.get('title')}")
                for k, v in iss.items():
                    print(f"      {k}: {v}")
        print(f"quests with issue type: {dict(counts)}")
        print(f"strictly valid (no hallucinated / wrong_type / relational): {strict_ok}/{len(rows)}")
    if csv_path:
        import csv, os
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["condition", "index", "attempts", "title", "validator_valid", "strict_valid",
                        "hallucinated", "wrong_type", "relational", "spliced_or_novel_wording"])
            w.writerows(table)
        print(f"\nwritten: {csv_path}")


if __name__ == "__main__":
    main()
