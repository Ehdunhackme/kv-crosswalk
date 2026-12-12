import re

from bench.scoring import score


def score_result(row, text):
    metric = row.get('metric')
    if metric not in ('ruler_any', 'ruler_all'):
        return score(row['task'], text, row['refs'])
    # RULER uses case-insensitive substring matches after control-character cleanup.
    prediction = re.sub(r'[\x00-\x1f]', '\n', text.strip()).strip().lower()
    matches = [float(reference.lower() in prediction) for reference in row['refs']]
    if not matches:
        raise ValueError('RULER example has no references')
    return max(matches) if metric == 'ruler_any' else sum(matches) / len(matches)
