"""Analyse the blind rating study (QuestForge, FGCT6020).

Input: the Google Forms CSV export (12 quests x coherence, world fit, appeal).
Quest groups come from the private answer key. Outputs group means,
per-quest means, paired rater comparisons and Kendall's W (agreement).

Usage: python analyse_ratings.py responses.csv
"""
import csv, statistics as st, sys

GROUP = {1: "rejected", 2: "auditfail", 3: "valid", 4: "human", 5: "valid", 6: "valid",
         7: "human", 8: "auditfail", 9: "human", 10: "auditfail", 11: "human", 12: "rejected"}
DIMS = ["coherence", "world_fit", "appeal"]


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return r


def main(path):
    rows = list(csv.reader(open(path, encoding="utf-8")))[1:]
    data = [[int(x) for x in r[1:37]] for r in rows]
    n = len(data)
    print(f"raters: {n}\n")
    with open("survey_per_quest.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["quest", "group"] + DIMS)
        for q in range(1, 13):
            means = [round(st.mean(d[(q - 1) * 3 + k] for d in data), 2) for k in range(3)]
            w.writerow([q, GROUP[q]] + means)
    print("group means (sd of rater-level means)")
    for g in ["human", "valid", "auditfail", "rejected"]:
        cells = []
        for k in range(3):
            per = [st.mean(d[(q - 1) * 3 + k] for q in GROUP if GROUP[q] == g) for d in data]
            cells.append(f"{DIMS[k]} {st.mean(per):.2f} ({st.stdev(per):.2f})")
        print(f"  {g:<10} " + "  ".join(cells))
    print("\nKendall's W across the 12 quests (0 = no agreement, 1 = full)")
    for k in range(3):
        R = [ranks([d[q * 3 + k] for q in range(12)]) for d in data]
        Rj = [sum(r[q] for r in R) for q in range(12)]
        S = sum((x - n * 13 / 2) ** 2 for x in Rj)
        print(f"  {DIMS[k]}: {12 * S / (n * n * (12 ** 3 - 12)):.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
