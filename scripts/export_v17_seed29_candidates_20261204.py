import csv
import hashlib
import io
import json
import math
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'research/competition_feedback_20261204/V17_R0_s29_block040_fixed_fusions'
SOURCES = {
    'B0': ('runs/P68_B0_s17/test/raw/epoch040.csv', '9ed31cfc3c679b6625cdddbbcabcb74206ac803b40d51db922993061f78d6c1b'),
    'F_S40': ('research/hypotheses_v16_20261202/delivery/F_S/raw_block040/test_predictions.csv', 'd3b8c2cb117804b0fa4e6b16bc7f97747dc7bc69e820222678246fc16926849f'),
    'R0_s29_b40': ('research/history_v17_20261203/test_distributions/R0_s29/block040.csv', 'bc0013db81961a2154acd059789af95ad8ccdfba58f8587013dc32a12874869e'),
}
COMBINATIONS = (
    ('submission_V17_B0_F_S040_R0_s29_block040_equal3.csv', ('B0', 'F_S40', 'R0_s29_b40')),
    ('submission_V17_B0_R0_s29_block040_equal2.csv', ('B0', 'R0_s29_b40')),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_rows(path, columns, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    content = stream.getvalue().encode('utf-8')
    require(not path.exists() or path.read_bytes() == content, 'Existing output differs: ' + str(path))
    path.write_bytes(content)


def main():
    template_path = ROOT / 'research/competition_update_20261125/source_text/sample_submission.csv'
    identities = [row['image_id'] for row in read(template_path)]
    require(len(identities) == len(set(identities)) == 1000, 'Invalid submission template')
    probabilities, provenance = {}, {}
    for name, (relative, expected) in SOURCES.items():
        path = ROOT / relative
        require(digest(path) == expected, 'Source hash changed: ' + name)
        rows = read(path)
        mapping = {row['image_id']: row for row in rows}
        require(len(rows) == len(mapping) == 1000 and set(mapping) == set(identities), 'Source ID mismatch: ' + name)
        probabilities[name] = {}
        for identity in identities:
            row = mapping[identity]
            probability, logit = float(row['probability']), float(row['logit'])
            require(math.isfinite(logit) and math.isfinite(probability) and 0 <= probability <= 1, 'Invalid score')
            exponential = math.exp(-abs(logit))
            restored = 1 / (1 + exponential) if logit >= 0 else exponential / (1 + exponential)
            require(abs(restored - probability) < 1e-12, 'Probability/logit mismatch')
            require(int(row['prediction']) == int(probability >= .5) and int(row['label']) == -1, 'Invalid test prediction')
            probabilities[name][identity] = probability
        provenance[name] = {'path': relative, 'sha256': expected}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT / 'export_audit.json'
    require(not manifest_path.exists(), 'This export is already frozen')
    outputs = []
    for filename, names in COMBINATIONS:
        fused, submissions = [], []
        for identity in identities:
            probability = math.fsum(probabilities[name][identity] for name in names) / len(names)
            prediction = int(probability >= .5)
            fused.append({'image_id': identity, 'probability': probability, 'prediction': prediction})
            submissions.append({'image_id': identity, 'label': prediction})
        path = OUTPUT / filename
        score_path = path.with_name(path.stem + '_probabilities.csv')
        write_rows(path, ('image_id', 'label'), submissions)
        write_rows(score_path, ('image_id', 'probability', 'prediction'), fused)
        outputs.append({'path': path.relative_to(ROOT).as_posix(), 'sha256': digest(path), 'models': list(names),
                        'weights': [1 / len(names)] * len(names), 'rows': len(submissions),
                        'predicted_AI': sum(row['label'] for row in submissions),
                        'predicted_real': sum(1 - row['label'] for row in submissions),
                        'probabilities_path': score_path.relative_to(ROOT).as_posix(), 'probabilities_sha256': digest(score_path),
                        'minimum_probability_margin': min(abs(row['probability'] - .5) for row in fused)})
    audit = {'created_at': datetime.now().astimezone().isoformat(), 'threshold': .5, 'ordinary_weights_only': True,
             'new_training': False, 'weights_or_threshold_searched': False, 'competition_accuracy': None,
             'selection_context': 'Feedback-driven follow-up after reported 0.783 and 0.770; fixed equal-probability formulas.',
             'template_path': template_path.relative_to(ROOT).as_posix(), 'template_sha256': digest(template_path),
             'sources': provenance, 'export_script_sha256': digest(Path(__file__)), 'outputs': outputs}
    manifest_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'outputs': outputs, 'audit_path': manifest_path.relative_to(ROOT).as_posix()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
