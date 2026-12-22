"""
Official MultiHiertt test-set scorer.

This is the scoring program that was used by the MultiHiertt CodaLab leaderboard
(https://codalab.lisn.upsaclay.fr/competitions/6738). The scoring functions below
are copied verbatim from it; only the file I/O was changed so it can run locally
now that CodaLab is shut down and the test annotations are public.

Usage:
    python evaluate_test.py output/final_predictions/test_predictions.json
    python evaluate_test.py my_preds.json --gold dataset/test_gold.json
"""
import argparse
import json
import re
import string

import numpy as np
from scipy.optimize import linear_sum_assignment


all_ops = ["add", "subtract", "multiply", "divide", "exp"]

def str_to_num(text):
    text = text.replace("$","")
    text = text.replace(",", "")
    text = text.replace("-", "")
    text = text.replace("%", "")
    try:
        num = float(text)
    except ValueError:
        if "const_" in text:
            text = text.replace("const_", "")
            if text == "m1":
                text = "-1"
            num = float(text)
        else:
            num = "n/a"
    return num

def program_tokenization(original_program):
    original_program = original_program.split(',')
    program = []
    for tok in original_program:
        tok = tok.strip()
        cur_tok = ''
        for c in tok:
            if c == ')':
                if cur_tok != '':
                    program.append(cur_tok)
                    cur_tok = ''
            cur_tok += c
            if c in ['(', ')']:
                program.append(cur_tok)
                cur_tok = ''
        if cur_tok != '':
            program.append(cur_tok)
    program.append('EOF')
    return program

def eval_program(program):
    '''
    calculate the numerical results of the program
    '''

    invalid_flag = 0
    this_res = "n/a"

    try:
        program = program[:-1]  # remove EOF
        # check structure
        for ind, token in enumerate(program):
            if ind % 4 == 0:
                if token.strip("(") not in all_ops:
                    return 1, "n/a"
            if (ind + 1) % 4 == 0:
                if token != ")":
                    return 1, "n/a"

        program = "|".join(program)
        steps = program.split(")")[:-1]

        res_dict = {}

        for ind, step in enumerate(steps):
            step = step.strip()

            if len(step.split("(")) > 2:
                invalid_flag = 1
                break
            op = step.split("(")[0].strip("|").strip()
            args = step.split("(")[1].strip("|").strip()

            arg1 = args.split("|")[0].strip()
            arg2 = args.split("|")[1].strip()

            if "#" in arg1:
                arg1 = res_dict[int(arg1.replace("#", ""))]
            else:
                arg1 = str_to_num(arg1)
                if arg1 == "n/a":
                    invalid_flag = 1
                    break

            if "#" in arg2:
                arg2 = res_dict[int(arg2.replace("#", ""))]
            else:
                arg2 = str_to_num(arg2)
                if arg2 == "n/a":
                    invalid_flag = 1
                    break

            if op == "add":
                this_res = arg1 + arg2
            elif op == "subtract":
                this_res = arg1 - arg2
            elif op == "multiply":
                this_res = arg1 * arg2
            elif op == "divide":
                this_res = arg1 / arg2
            elif op == "exp":
                this_res = arg1 ** arg2

            res_dict[ind] = this_res

        if this_res != "n/a":
            this_res = round(this_res, 5)

    except:
        invalid_flag = 1

    return invalid_flag, this_res

# From here through get_metric was originally copied from:
# https://github.com/allenai/allennlp-reading-comprehension/blob/master/allennlp_rc/eval/drop_eval.py
def _remove_articles(text):
    regex = re.compile(r"\b(a|an|the)\b", re.UNICODE)
    return re.sub(regex, " ", text)


def _white_space_fix(text):
    return " ".join(text.split())


EXCLUDE = set(string.punctuation)


def _remove_punc(text):
    if not _is_number(text):
        return "".join(ch for ch in text if ch not in EXCLUDE)
    else:
        return text


def _lower(text):
    return text.lower()


def _tokenize(text):
    return re.split(" |-", text)


def _normalize_answer(text):
    """Lower text and remove punctuation, articles and extra whitespace."""

    parts = [
        _white_space_fix(_remove_articles(_normalize_number(_remove_punc(_lower(token)))))
        for token in _tokenize(text)
    ]
    parts = [part for part in parts if part.strip()]
    normalized = " ".join(parts).strip()
    return normalized


def _is_number(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


def _normalize_number(text):
    if _is_number(text):
        return str(float(text))
    else:
        return text


def _answer_to_bags(answer):
    raw_spans = [answer]
    normalized_spans = []
    token_bags = []
    for raw_span in raw_spans:
        normalized_span = _normalize_answer(raw_span)
        normalized_spans.append(normalized_span)
        token_bags.append(set(normalized_span.split()))
    return normalized_spans, token_bags


def _align_bags(predicted, gold):
    """
    Takes gold and predicted answer sets and first finds the optimal 1-1 alignment
    between them and gets maximum metric values over all the answers.
    """
    scores = np.zeros([len(gold), len(predicted)])
    for gold_index, gold_item in enumerate(gold):
        for pred_index, pred_item in enumerate(predicted):
            if _match_numbers_if_present(gold_item, pred_item):
                scores[gold_index, pred_index] = _compute_f1(pred_item, gold_item)
    row_ind, col_ind = linear_sum_assignment(-scores)

    max_scores = np.zeros([max(len(gold), len(predicted))])
    for row, column in zip(row_ind, col_ind):
        max_scores[row] = max(max_scores[row], scores[row, column])
    return max_scores


def _compute_f1(predicted_bag, gold_bag):
    intersection = len(gold_bag.intersection(predicted_bag))
    if not predicted_bag:
        precision = 1.0
    else:
        precision = intersection / float(len(predicted_bag))
    if not gold_bag:
        recall = 1.0
    else:
        recall = intersection / float(len(gold_bag))
    f1 = (
        (2 * precision * recall) / (precision + recall)
        if not (precision == 0.0 and recall == 0.0)
        else 0.0
    )
    return f1


def _match_numbers_if_present(gold_bag, predicted_bag):
    gold_numbers = set()
    predicted_numbers = set()
    for word in gold_bag:
        if _is_number(word):
            gold_numbers.add(word)
    for word in predicted_bag:
        if _is_number(word):
            predicted_numbers.add(word)
    if (not gold_numbers) or gold_numbers.intersection(predicted_numbers):
        return True
    return False

def get_span_selection_metrics(predicted, gold):
    """
    Takes a predicted answer and a gold answer (that are both either a string or a list of
    strings), and returns exact match and the DROP F1 metric for the prediction.  If you are
    writing a script for evaluating objects in memory (say, the output of predictions during
    validation, or while training), this is the function you want to call, after using
    :func:`answer_json_to_strings` when reading the gold answer from the released data file.
    """
    predicted_bags = _answer_to_bags(predicted)
    gold_bags = _answer_to_bags(gold)

    if set(predicted_bags[0]) == set(gold_bags[0]) and len(predicted_bags[0]) == len(gold_bags[0]):
        exact_match = 1.0
    else:
        exact_match = 0.0

    f1_per_bag = _align_bags(predicted_bags[1], gold_bags[1])
    f1 = np.mean(f1_per_bag)
    f1 = round(f1, 2)
    return exact_match, f1

def evaluate_program_result(pred_prog, gold_prog):
    '''
    execution acc
    execution acc == exact match == f1
    '''
    invalid_flag, exe_res = eval_program(pred_prog)

    gold = program_tokenization(gold_prog)
    invalid_flag, exe_gold_res = eval_program(gold)

    if invalid_flag:
        print(gold)
    if exe_res == exe_gold_res:
        exe_acc = 1
    else:
        exe_acc = 0
    

    return exe_acc, exe_acc

def evaluate_span_program_result(span_ans, prog_ans):
    span_ans = str(span_ans)
    if str_to_num(span_ans) != "n/a":
        span_ans = str_to_num(span_ans)
        if abs(prog_ans - span_ans) < min(abs(min(prog_ans, span_ans) / 1000), 0.1):
            exact_match, f1 = 1, 1
        else:
            exact_match, f1 = 0, 0
    else:
        exact_match, f1 = get_span_selection_metrics(span_ans, str(prog_ans))
    return exact_match, f1


def evaluation_prediction_result(prediction_json_in, test_file_json_in):
    exact_match_total, f1_total = 0, 0
    prediction_dict = {}
    prediction_data = json.load(open(prediction_json_in))

    for example in prediction_data:
        uid = example["uid"]
        pred_ans = example["predicted_ans"]
        pred_program = example["predicted_program"]

        prediction_dict[uid] = {
            "uid": uid,
            "predicted_ans": pred_ans,
            "predicted_program": pred_program
        }

    orig_data = json.load(open(test_file_json_in))
    num_examples = len(orig_data)

    for example in orig_data:
        uid = example["uid"]
        pred = prediction_dict[uid]

        gold_prog = example["qa"]["program"]
        gold_ans = example["qa"]["answer"]

        # both program generation
        if pred["predicted_program"] and gold_prog:
            exact_acc, f1_acc = evaluate_program_result(pred["predicted_program"], gold_prog)
        # both span selection
        elif not pred["predicted_program"] and not gold_prog:
            exact_acc, f1_acc = get_span_selection_metrics(pred["predicted_ans"], gold_ans)
        # gold is span selection, pred is program generation
        elif not pred["predicted_program"] and gold_prog:
            exact_acc, f1_acc = evaluate_span_program_result(span_ans = pred["predicted_ans"], prog_ans = gold_ans)
        # gold is program generation, pred is span selection
        elif pred["predicted_program"] and not gold_prog:
            exact_acc, f1_acc = evaluate_span_program_result(span_ans = gold_ans, prog_ans = pred["predicted_ans"])

        exact_match_total += exact_acc
        f1_total += f1_acc
    exact_match_score, f1_score = exact_match_total / num_examples * 100, f1_total / num_examples * 100

    return exact_match_score, f1_score


def main():
    parser = argparse.ArgumentParser(description="Score MultiHiertt test predictions (Exact Match / F1).")
    parser.add_argument("prediction_file", help="test_predictions.json: a list of {uid, predicted_ans, predicted_program}")
    parser.add_argument("--gold", default="dataset/test_gold.json", help="gold test annotations (default: dataset/test_gold.json)")
    args = parser.parse_args()

    gold_uids = {example["uid"] for example in json.load(open(args.gold))}
    pred_uids = {example["uid"] for example in json.load(open(args.prediction_file))}
    missing = gold_uids - pred_uids
    if missing:
        raise SystemExit(f"{len(missing)} of {len(gold_uids)} test uids have no prediction, e.g. {sorted(missing)[:3]}. "
                         "The leaderboard required a prediction for every test example.")

    exact_match_score, f1_score = evaluation_prediction_result(args.prediction_file, args.gold)
    print(f"Exact Match: {exact_match_score:.2f}")
    print(f"F1: {f1_score:.2f}")


if __name__ == "__main__":
    main()
