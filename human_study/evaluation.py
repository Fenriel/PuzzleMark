from sklearn.metrics import confusion_matrix

from results import ROUNDS, GROUPS, GROUND_TRUTH, PYTHON_GROUP_RESULTS, JAVA_GROUP_RESULTS

RESULTS = {
    'python': PYTHON_GROUP_RESULTS,
    'java': JAVA_GROUP_RESULTS
}


def cal_metrics(preds, labels):
    cm = confusion_matrix(
        [1 if l == 1 else 0 for l in labels],
        [1 if p == 1 else 0 for p in preds]
    )
    tn, fp, fn, tp = cm.ravel()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    return {
        'precision': round(precision * 100, 2),
        'recall': round(recall * 100, 2),
        'f1': round(f1 * 100, 2),
        # 'fpr': round(fpr * 100, 2)
    }


def evaluation(user_answer, ground_truth):
    eval_results = {}

    for r in ROUNDS:
        groups = user_answer[r]
        for group_name in groups.keys():
            labels = ground_truth[group_name]
            predictions = groups[group_name]
            metrics = cal_metrics(predictions, labels)
            if r not in eval_results:
                eval_results[r] = {}
            eval_results[r][group_name] = metrics

    return eval_results


def avg_eval(lang):
    print(f"{lang} testing ...\n")
    groups = GROUPS[lang]
    user_answers = RESULTS[lang]
    ground_truth = GROUND_TRUTH[lang]

    n = len(user_answers)
    avg_precision = {r: {k: 0.0 for k in groups.keys()} for r in ROUNDS}
    avg_recall = {r: {k: 0.0 for k in groups.keys()} for r in ROUNDS}
    avg_f1 = {r: {k: 0.0 for k in groups.keys()} for r in ROUNDS}
    for user_answer in user_answers:
        print(f"********** User ID: {user_answer['id']} **********")
        res = evaluation(user_answer, ground_truth)
        for r in res.keys():
            print(f'===== {r} =====')
            for g in res[r].keys():
                metrics = res[r][g]
                avg_precision[r][g] += metrics['precision']
                avg_recall[r][g] += metrics['recall']
                avg_f1[r][g] += metrics['f1']
                print(f"{g}: {metrics}")
        print()

    print("********** Average Results **********\n")
    for r in avg_precision.keys():
        print(f"===== {r} =====")
        for g in avg_precision[r].keys():
            avg_precision[r][g] = round(avg_precision[r][g] / n, 2)
            avg_recall[r][g] = round(avg_recall[r][g] / n, 2)
            avg_f1[r][g] = round(avg_f1[r][g] / n, 2)
            print(f"{g}: Precision: {avg_precision[r][g]}, Recall: {avg_recall[r][g]}, F1: {avg_f1[r][g]}")


def vote_eval(lang):
    print(f"{lang} testing ...\n")
    groups = GROUPS[lang]
    user_answers = RESULTS[lang]
    ground_truth = GROUND_TRUTH[lang]
    n = len(user_answers)  # number of users
    m = 20  # number of questions
    vote_n = (n - 1 >> 1) + 1

    vote_answers = {
        r: {k: [0] * m for k in groups.keys()} for r in ROUNDS
    }
    for user_answer in user_answers:
        for r in vote_answers.keys():
            groups = user_answer[r]
            for group_name in groups.keys():
                pred_list = groups[group_name]
                vote_list = vote_answers[r][group_name]
                vote_answers[r][group_name] = [a + b for a, b in zip(vote_list, pred_list)]

    for r in vote_answers.keys():
        print(f"===== {r} =====")
        for group_name in vote_answers[r].keys():
            vote_list = vote_answers[r][group_name]
            for i in range(m):
                vote_list[i] = 1 if vote_list[i] >= vote_n else 0
            metrics = cal_metrics(vote_list, ground_truth[group_name])
            print(f"{group_name}: {metrics}")


if __name__ == '__main__':
    avg_eval('java')
    print()
