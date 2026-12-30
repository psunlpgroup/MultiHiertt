"""MultiHiertt-Verified evaluator v1.0.0. Python 3.9+, standard library only."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Context, Decimal, DecimalException, ROUND_HALF_EVEN, Underflow, localcontext
import json
import math
from pathlib import Path
import re
import unicodedata

VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parent
MODES = ("auto", "program", "answer-only")
CONTEXT = Context(prec=50, rounding=ROUND_HALF_EVEN, Emin=-1000, Emax=1000)
CONTEXT.traps[Underflow] = True
CONSTANTS = {"const_" + str(i): Decimal(i) for i in
             (*range(1, 11), 100, 1000, 10000, 100000, 1000000, 10000000, 1000000000)}
CONSTANTS["const_m1"] = Decimal(-1)
NUMBER = re.compile(
    r"(?P<sign>[+-]?)\s*(?:\$\s*)?"
    r"(?P<value>(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[Ee][+-]?[0-9]{1,3})?)\s*(?P<percent>%?)"
)
STEP = re.compile(r"([a-z]+)\s*\(\s*([^,()]+),\s*([^,()]+)\)", re.ASCII)
OPS = {"add", "subtract", "multiply", "divide", "exp"}
MAX_STEPS = 50
# Submitted answers may differ from the gold value by 0.1%, capped at 0.1. Programs may not.
ANSWER_REL_TOL, ANSWER_ABS_CAP = Decimal("0.001"), Decimal("0.1")


class Invalid(ValueError):
    """An unscorable prediction. Bad gold and invalid files raise ValueError instead."""


def scalar(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise Invalid("non_scalar")
    if isinstance(value, float) and not math.isfinite(value):
        raise Invalid("nonfinite")
    if isinstance(value, Decimal) and not value.is_finite():
        raise Invalid("nonfinite")
    text = unicodedata.normalize("NFC", str(value)).strip().replace("−", "-")
    if not text or len(text) > 16384:
        raise Invalid("empty_or_long")
    return text


def parse_number(value):
    """Parse the entire field. Only an explicit percent suffix divides by 100."""
    s = scalar(value)
    if len(s) > 128:
        raise Invalid("bad_number")
    accounting = s.startswith("(") and s.endswith(")")
    if accounting:
        s = s[1:-1].strip()
    if s.startswith("$"):
        s = s[1:].strip()
        if "$" in s:
            raise Invalid("bad_number")
    match = NUMBER.fullmatch(s)
    if not match or (accounting and match["sign"]):
        raise Invalid("bad_number")
    val = Decimal(match["value"].replace(",", ""))
    if len(val.as_tuple().digits) > 50 or abs(val.adjusted()) > 100:
        raise Invalid("numeric_range")
    if accounting or match["sign"] == "-":
        val = val.copy_negate()
    if match["percent"]:
        with localcontext(CONTEXT):
            val = val / Decimal(100)
    return val


def as_number(value):
    try:
        return parse_number(value)
    except Invalid:
        return None


def program_steps(program):
    """Read either the original four-token steps or the comma-separated DSL."""
    if isinstance(program, str):
        text = program.strip()
        if len(text) > 16384:
            raise Invalid("program_length")
        parts = re.split(r"(?<=\))\s*,\s*", text)
        if len(parts) > MAX_STEPS:
            raise Invalid("step_limit")
        for step in parts:
            match = STEP.fullmatch(step)
            if not match:
                raise Invalid("syntax")
            op, a, b = match.groups()
            yield op, a.strip(), b.strip()
    elif isinstance(program, list):
        tokens = program[:-1] if program and program[-1] == "EOF" else program
        if not tokens or len(tokens) % 4 or len(tokens) > 4 * MAX_STEPS:
            raise Invalid("token_count")
        for i in range(0, len(tokens), 4):
            op, a, b, close = tokens[i:i+4]
            if not isinstance(op, str) or not op.endswith("(") or close != ")":
                raise Invalid("token_syntax")
            yield op[:-1], scalar(a), scalar(b)
    else:
        raise Invalid("program_type")


def execute(program):
    """Return the unrounded result. No eval, forward references or partial credit."""
    values = []

    def operand(token):
        if len(token) > 128:
            raise Invalid("operand_length")
        if token.startswith("#"):
            if not re.fullmatch(r"#(?:0|[1-9][0-9]?)", token) or int(token[1:]) >= len(values):
                raise Invalid("bad_reference")
            return values[int(token[1:])]
        if token.lower() in CONSTANTS:
            return CONSTANTS[token.lower()]
        return parse_number(token)

    try:
        with localcontext(CONTEXT):
            for op, x, y in program_steps(program):
                if op not in OPS:
                    raise Invalid("unknown_op")
                a, b = operand(x), operand(y)
                if op == "add":
                    value = a + b
                elif op == "subtract":
                    value = a - b
                elif op == "multiply":
                    value = a * b
                elif op == "divide":
                    if not b:
                        raise Invalid("division_by_zero")
                    value = a / b
                else:
                    if abs(b) > 1000 or (not a and b <= 0):
                        raise Invalid("bad_exponent")
                    value = a ** b
                if not value.is_finite() or (value and abs(value.adjusted()) > 300):
                    raise Invalid("numeric_range")
                values.append(value)
    except DecimalException as exc:
        raise Invalid("arithmetic_error") from exc
    if not values:
        raise Invalid("empty_program")
    return values[-1]


def rounded(value):
    with localcontext(CONTEXT) as ctx:
        ctx.prec = 320
        return round(value, 5)


def within_tolerance(actual, target):
    """Allow for rounding in a written answer. The sign and percent scale must still be right."""
    with localcontext(CONTEXT):
        return abs(actual - target) <= min(abs(target) * ANSWER_REL_TOL, ANSWER_ABS_CAP)


def tokens(text):
    # Keep list boundaries, numeric signs and decimal points. Do not concatenate years.
    text = scalar(text).casefold().replace("’", "'")
    text = re.sub(r"(?<=[a-z])[-‐‑–—](?=[a-z])", " ", text)
    text = re.sub(r"(?<=[a-z])[.'](?=[a-z])", "", text)
    parts = re.findall(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)%?|[^\W\d_]+|[<>≤≥]", text)
    return [p for p in parts if p not in {"a", "an", "the"}]


def span_metrics(predicted, expected):
    """Numeric spans are exact. Text EM respects order, F1 counts token occurrences."""
    target = as_number(expected)
    if target is not None:
        actual = predicted if isinstance(predicted, Decimal) else as_number(predicted)
        correct = int(actual is not None and actual == target)
        return correct, float(correct)
    a, b = tokens(predicted), tokens(expected)
    if not a or not b:
        return 0, 0.0
    em = int(a == b)
    numbers = {t for t in b if any(c.isdigit() for c in t)}
    if numbers and numbers.isdisjoint(a):
        return em, 0.0
    common = sum((Counter(a) & Counter(b)).values())
    return em, round(2 * common / (len(a) + len(b)), 2)


def compare(value, gold, arithmetic, tolerant=False):
    if arithmetic:
        actual = value if isinstance(value, Decimal) else parse_number(value)
        target = parse_number(gold)
        ok = int(rounded(actual) == rounded(target) or (tolerant and within_tolerance(actual, target)))
        return ok, float(ok)
    return span_metrics(value, gold)


def score_one(qa, prediction, mode="auto", alternatives=()):
    if mode not in MODES:
        raise ValueError("unknown mode")
    arithmetic = qa["question_type"] == "arithmetic"
    p = prediction.get("predicted_program", prediction.get("program"))
    present = not (p is None or p == "" or p == [])
    use_program = mode != "answer-only" and (present or (mode == "program" and arithmetic))
    result = {"route": "program" if use_program else "answer", "em": 0, "f1": 0.0}
    try:
        if use_program:
            if not present:
                raise Invalid("missing_program")
            value = execute(p)
        else:
            value = scalar(prediction.get("predicted_ans", prediction.get("answer")))
        result["value"] = str(value)
        for n, gold in enumerate([qa["answer"], *alternatives]):
            em, f1 = compare(value, gold, arithmetic, tolerant=not use_program)
            if (em, f1) > (result["em"], result["f1"]):
                result.update(em=em, f1=f1)
                if n:
                    result["alias"] = n
            if em:
                break
    except Invalid as exc:
        result["error"] = str(exc)
    return result


def indexed(rows, label):
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{label} must be a nonempty JSON array")
    items = {}
    for i, row in enumerate(rows):
        uid = row.get("uid") if isinstance(row, dict) else None
        if not isinstance(uid, str) or not uid.strip():
            raise ValueError(f"invalid {label} UID at index {i}")
        if uid in items:
            raise ValueError(f"duplicate {label} UID {uid}")
        items[uid] = row
    return items


def summarize(rows):
    count = len(rows)
    exact = sum(r["em"] for r in rows)
    return dict(count=count, correct=exact, em=100 * exact / count,
                f1=100 * math.fsum(r["f1"] for r in rows) / count,
                invalid=sum("error" in r for r in rows))


def evaluate(gold, predictions, mode="auto", *, aliases=None, details=False):
    """Evaluate complete UID-aligned arrays. EM and F1 are macro percentages."""
    if mode not in MODES:
        raise ValueError("unknown mode")
    labels = indexed(gold, "gold")
    preds = indexed(predictions, "prediction")
    missing, extra = labels.keys() - preds.keys(), preds.keys() - labels.keys()
    if missing or extra:
        raise ValueError(f"UID mismatch, {len(missing)} missing {sorted(missing)[:3]}, "
                         f"{len(extra)} extra {sorted(extra)[:3]}")
    if aliases is None:
        aliases = {}
    if not isinstance(aliases, dict) or aliases.keys() - labels.keys():
        raise ValueError("aliases must map known UIDs to lists of alternate answers")
    rows = []
    for uid, row in labels.items():
        qa = row.get("qa")
        if not isinstance(qa, dict) or "answer" not in qa or qa.get("question_type") not in (
                "arithmetic", "span_selection"):
            raise ValueError(f"invalid gold {uid}, supply labeled dev.json or test_gold.json")
        alternatives = aliases.get(uid, [])
        if not isinstance(alternatives, list):
            raise ValueError(f"invalid alias list {uid}")
        try:
            for target in [qa["answer"], *alternatives]:
                if qa["question_type"] == "arithmetic":
                    parse_number(target)
                elif as_number(target) is None and not tokens(target):
                    raise Invalid("empty span")
        except Invalid as exc:
            raise ValueError(f"invalid gold/alias for {uid}: {exc}") from exc
        pred = preds[uid]
        for primary, secondary in (("predicted_ans", "answer"), ("predicted_program", "program")):
            if primary in pred and secondary in pred:
                raise ValueError(f"ambiguous fields for {uid}: {primary}, {secondary}")
        if not pred.keys() & {"predicted_ans", "predicted_program", "answer", "program"}:
            raise ValueError(f"no prediction fields for {uid}")
        result = score_one(qa, pred, mode, alternatives)
        rows.append({"uid": uid, "type": qa["question_type"], **result})
    scores = dict(version=VERSION, mode=mode, **summarize(rows))
    scores["by_type"] = {t: summarize([r for r in rows if r["type"] == t])
                         for t in sorted({r["type"] for r in rows})}
    scores["routes"] = dict(Counter(r["route"] for r in rows))
    scores["alias_uids"] = len(aliases)
    scores["alias_matches"] = sum("alias" in r and r["em"] for r in rows)
    if details:
        scores["details"] = rows
    return scores


def read_json(path):
    def reject(value):
        raise ValueError(f"nonfinite JSON number {value}")
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON field {key!r}")
            obj[key] = value
        return obj
    with Path(path).open(encoding="utf-8-sig") as f:
        return json.load(f, parse_float=Decimal, parse_constant=reject, object_pairs_hook=unique)


def evaluation_prediction_result(prediction_json_in, test_file_json_in, mode="auto"):
    """Two-number return interface matching the old scorer."""
    result = evaluate(read_json(test_file_json_in), read_json(prediction_json_in), mode)
    return result["em"], result["f1"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--gold", type=Path, default=ROOT/"dataset"/"test_gold.json")
    parser.add_argument("--mode", choices=(*MODES, "program-based"), default="auto")
    parser.add_argument("--aliases", type=Path, help="optional JSON object {uid: [alternatives]}")
    parser.add_argument("--details", type=Path, help="write a new per-UID JSONL file")
    parser.add_argument("--json", action="store_true", help="print machine-readable summary")
    args = parser.parse_args()
    try:
        mode = "program" if args.mode == "program-based" else args.mode
        result = evaluate(read_json(args.gold), read_json(args.predictions), mode,
                          aliases=read_json(args.aliases) if args.aliases else None,
                          details=args.details is not None)
        if args.details:
            with args.details.open("x", encoding="utf-8") as f:
                for row in result.pop("details"):
                    f.write(json.dumps(row, ensure_ascii=True) + "\n")
    except (ValueError, OSError, DecimalException, RecursionError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, allow_nan=False, sort_keys=True))
    else:
        print(f"MultiHiertt-Verified {VERSION}  mode={mode}  N={result['count']}  "
              f"invalid={result['invalid']}  aliases={result['alias_uids']}")
        print(f"Exact Match: {result['em']:.4f}\nF1: {result['f1']:.4f}")
        for t, r in result["by_type"].items():
            print(f"{t}  N={r['count']}  EM={r['em']:.4f}  F1={r['f1']:.4f}")


if __name__ == "__main__":
    main()
