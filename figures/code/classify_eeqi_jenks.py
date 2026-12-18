"""Exact Fisher–Jenks five-class classification of EEQI for maps.
Requires Python 3.9+; standard library only. No GIS or random seed required.

Usage:
    python classify_eeqi_jenks.py --input EEQI_min_max_byHydroID.csv --out jenks_results

Scores are treated as exact decimal numbers as stored in the input CSV.
Identical numerical values are never split. Equal-cost candidate splits use
the smallest split index, evaluated from the last class backwards.
"""
import argparse
import csv
import hashlib
import json
from bisect import bisect_left
from collections import Counter
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from pathlib import Path

COLORS = ("#EDF6E7", "#B5E0B5", "#74C5C2", "#449FC1", "#076BA9")
K = 5
METHOD = "Exact Fisher-Jenks natural breaks (5 classes)"


def exact_jenks(scores, k=K):
    """Return exact upper bounds, class counts, within-class SSE, total SSE.

    Dynamic programming on sorted unique values with frequency weights.
    Fractions make costs and ties exact for the decimal values in the CSV.
    """
    if any(not x.is_finite() for x in scores):
        raise ValueError("EEQI must be finite")
    freq = Counter(scores)
    values = sorted(freq)
    m = len(values)
    if not 1 <= k <= m:
        raise ValueError(f"Need at least {k} distinct finite values; found {m}")
    w, s, q = [0], [Fraction(0)], [Fraction(0)]
    for x in values:
        f = freq[x]
        z = Fraction(x)
        w.append(w[-1] + f)
        s.append(s[-1] + f*z)
        q.append(q[-1] + f*z*z)

    def loss(i, j):
        return q[j]-q[i]-(s[j]-s[i])**2/(w[j]-w[i])

    # Cache exact costs for each nonempty contiguous interval.
    cost = [[None]*(m+1) for _ in range(m)]
    for i in range(m):
        for j in range(i+1, m+1):
            cost[i][j] = loss(i, j)
    dp = [[None]*(m+1) for _ in range(k+1)]
    prev = [[None]*(m+1) for _ in range(k+1)]
    dp[0][0] = Fraction(0)
    for c in range(1, k+1):
        for j in range(c, m+1):
            best, split = None, None
            for i in range(c-1, j):
                if dp[c-1][i] is None:
                    continue
                candidate = dp[c-1][i] + cost[i][j]
                if best is None or candidate < best:
                    best, split = candidate, i
            dp[c][j], prev[c][j] = best, split
    ends, j = [], m
    for c in range(k, 0, -1):
        ends.append(j)
        j = prev[c][j]
    assert j == 0
    ends.reverse()
    starts = [0] + ends[:-1]
    upper = [values[j-1] for j in ends]
    counts = [w[j]-w[i] for i,j in zip(starts,ends)]
    return upper, counts, dp[k][m], cost[0][m]


def read_scores(path, id_col="HydroID", score_col="EEQI_min_max"):
    rows, seen = [], set()
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {id_col, score_col}.issubset(reader.fieldnames):
            raise ValueError(f"Missing required columns: {id_col}, {score_col}")
        for line_no, row in enumerate(reader, 2):
            try:
                hid = int(row[id_col])
                x = Decimal(row[score_col])
            except (TypeError, ValueError, InvalidOperation) as e:
                raise ValueError(f"Invalid ID or EEQI at line {line_no}") from e
            if hid in seen or not x.is_finite():
                raise ValueError(f"Duplicate HydroID or nonfinite EEQI at line {line_no}")
            seen.add(hid)
            rows.append((hid, x))
    if not rows:
        raise ValueError("No observations")
    return sorted(rows)


def write_csv(path, fields, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def dec_string(x):
    return format(x, "f")


def fraction_string(x):
    with localcontext() as ctx:
        ctx.prec = 30
        return str(Decimal(x.numerator)/Decimal(x.denominator))


def run(input_path, out, id_col, score_col, expected_n, dataset):
    rows = read_scores(input_path, id_col, score_col)
    if expected_n is not None and len(rows) != expected_n:
        raise ValueError(f"Expected {expected_n} rows; found {len(rows)}")
    scores = [x for _,x in rows]
    upper, counts, sse, total = exact_jenks(scores)
    lower = [min(scores)] + upper[:-1]
    classes = [(hid, x, bisect_left(upper,x)+1) for hid,x in rows]
    observed = Counter(c for _,_,c in classes)
    if [observed[c] for c in range(1, K+1)] != counts:
        raise AssertionError("Class counts disagree")
    assert all(1 <= c <= K for _,_,c in classes)
    assert sum(counts) == len(rows) and all(n > 0 for n in counts)
    precision = 4
    # Increase display precision if rounding makes two endpoints indistinguishable.
    endpoints = [lower[0]] + upper
    while len({f"{x:.{precision}f}" for x in endpoints}) != K+1:
        precision += 1
    breaks = []
    for c, (lo,hi,count,color) in enumerate(zip(lower,upper,counts,COLORS),1):
        # Labels are display-only; exact intervals are enforced by the CSV and assignments.
        left = "[" if c == 1 else "("
        breaks.append(dict(class_id=c,lower_bound=dec_string(lo),upper_bound=dec_string(hi),
                           n_subwatersheds=count,classification_method=METHOD,
                           source_script="classify_eeqi_jenks.py",
                           legend_label=f"{left}{lo:.{precision}f}, {hi:.{precision}f}]",
                           fill_color_hex=color,outline_color_hex="#A6A6A6",
                           lower_bound_inclusive="YES" if c == 1 else "NO",
                           upper_bound_inclusive="YES"))
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/"Fig4_EEQI_class_breaks.csv", list(breaks[0]), breaks)
    write_csv(out/"Fig4_EEQI_class_by_HydroID.csv",["HydroID","EEQI","EEQI_class"],
              [dict(HydroID=i,EEQI=dec_string(x),EEQI_class=c) for i,x,c in classes])
    meta = dict(dataset=dataset, input_filename=input_path.name,
                input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                method=METHOD, k=K, n=len(rows), unique_values=len(set(scores)),
                bounds=[dec_string(x) for x in endpoints], counts=counts,
                total_within_class_SSE=fraction_string(sse),
                total_SSE=fraction_string(total),
                goodness_of_variance_fit=fraction_string(1-sse/total),
                objective="Minimum unweighted sum of squared deviations within five contiguous classes (one weight per subwatershed)",
                tie_policy="Do not split identical values; when objective ties, use smallest split index for each DP state.",
                interval_policy="[min,b1], (b1,b2], (b2,b3], (b3,b4], (b4,max]",
                legend_decimal_places=precision, legend_note="Rounded for display only; class assignment uses exact bounds.",
                qa="PASS: unique HydroIDs, finite EEQI, five nonempty classes, count and interval reconciliation")
    (out/"Fig4_EEQI_jenks_QA.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="New output directory; must not already exist")
    p.add_argument("--id-column", default="HydroID")
    p.add_argument("--score-column", default="EEQI_min_max")
    p.add_argument("--expected-n", type=int, default=187)
    p.add_argument("--dataset", default="UNSPECIFIED_INPUT_VERSION")
    a = p.parse_args()
    run(a.input,a.out,a.id_column,a.score_column,a.expected_n,a.dataset)


if __name__ == "__main__":
    main()
