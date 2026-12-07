import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as xml
import zipfile


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/next_round_v3_20261126'
OUTPUT = ROOT / 'outputs/remaining_v3_20261126'
NAMESPACE = {'main': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
VARIANTS = ('GJ', 'SJ', 'LJ')
DETAIL_FIELDS = (
    ('epoch', '轮次'), ('predicted_real', '预测真实'), ('predicted_AI', '预测AI'),
    ('mean_AI_probability', '平均AI概率'), ('median_AI_probability', '中位AI概率'),
    ('probability_p10', '概率10%分位'), ('probability_p90', '概率90%分位'),
    ('near_threshold_040_060', '概率0.4至0.6数'), ('flips_vs_previous_epoch', '相邻轮次改判'),
    ('real_to_AI', '真实预测转AI'), ('AI_to_real', 'AI预测转真实'),
    ('logit_Spearman_vs_previous', '相邻排序相关'), ('mean_logit_change', '平均logit变化'),
    ('train_accuracy', '训练准确率'), ('raw_dev_accuracy', '原图验证准确率'),
    ('raw_dev_bce', '原图验证BCE'), ('raw_dev_auc', '原图验证AUC'), ('learning_rate', '学习率'),
)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def numeric(value):
    if value == '':
        return None
    return float(value) if any(symbol in value.lower() for symbol in ('.', 'e')) else int(value)


def prepare():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sheets = []
    comparison_fields = [('epoch', '轮次')]
    for variant in VARIANTS:
        comparison_fields += [(f'{variant}_predicted_real', f'{variant}预测真实'),
                              (f'{variant}_predicted_AI', f'{variant}预测AI'),
                              (f'{variant}_flips_vs_previous_epoch', f'{variant}相邻改判')]
    for name, source, fields in [
        ('并排对照', STATE / 'test_distribution_side_by_side.csv', comparison_fields),
        *[(f'{variant}逐轮', STATE / 'delivery' / variant / f'distribution_{variant}.csv', DETAIL_FIELDS)
          for variant in VARIANTS],
    ]:
        rows = read_csv(source)
        if [int(row['epoch']) for row in rows] != list(range(1, 41)):
            raise ValueError(f'Incomplete all40 distribution: {source}')
        sheets.append({'name': name, 'headers': [label for _, label in fields],
                       'fields': [key for key, _ in fields],
                       'rows': [[numeric(row[key]) for key, _ in fields] for row in rows],
                       'source': str(source.relative_to(ROOT)),
                       'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest()})
    (OUTPUT / 'workbook_data.json').write_text(json.dumps({'sheets': sheets}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'prepared': True, 'sheets': len(sheets), 'rows_per_sheet': 40}))


def column_index(reference):
    letters = re.match(r'[A-Z]+', reference).group()
    index = 0
    for letter in letters:
        index = index * 26 + ord(letter) - ord('A') + 1
    return index - 1


def verify():
    data = json.loads((OUTPUT / 'workbook_data.json').read_text(encoding='utf-8'))
    path = OUTPUT / '剩余三项实验逐轮测试预测分布.xlsx'
    with zipfile.ZipFile(path) as archive:
        strings = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            strings = [''.join(item.itertext()) for item in xml.fromstring(archive.read('xl/sharedStrings.xml'))]
        for index, sheet in enumerate(data['sheets'], 1):
            source = ROOT / sheet['source']
            if hashlib.sha256(source.read_bytes()).hexdigest() != sheet['source_sha256']:
                raise ValueError('Source changed')
            document = xml.fromstring(archive.read(f'xl/worksheets/sheet{index}.xml'))
            values = {}
            for cell in document.findall('.//main:sheetData/main:row/main:c', NAMESPACE):
                value = cell.find('main:v', NAMESPACE)
                if cell.attrib.get('t') == 's':
                    parsed = strings[int(value.text)]
                elif cell.attrib.get('t') == 'inlineStr':
                    parsed = ''.join(cell.find('main:is', NAMESPACE).itertext())
                elif cell.attrib.get('t') == 'str':
                    parsed = value.text if value is not None else ''
                elif value is None:
                    continue
                else:
                    parsed = float(value.text)
                values[cell.attrib['r']] = parsed
            headers = [value for reference, value in values.items() if re.search(r'\d+$', reference).group() == '5']
            if headers != sheet['headers']:
                raise ValueError('Exported headers differ')
            for offset, expected_row in enumerate(sheet['rows'], 6):
                actual_row = {column_index(reference): value for reference, value in values.items()
                              if int(re.search(r'\d+$', reference).group()) == offset}
                for column, expected in enumerate(expected_row):
                    actual = actual_row.get(column)
                    if expected is None:
                        if actual not in (None, ''):
                            raise ValueError('Missing value became a number')
                    elif actual is None or abs(actual - expected) > 1e-12:
                        raise ValueError(f'Exported numeric value differs: {sheet["name"]}, {offset}, {column}')
            if document.find('.//main:pane', NAMESPACE) is None:
                raise ValueError('Header panes missing')
    result = {'passed': True, 'sheets': 4, 'epochs_per_sheet': 40,
              'all_numeric_values_checked_against_sources': True,
              'workbook_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (OUTPUT / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'verify'))
    arguments = parser.parse_args()
    prepare() if arguments.command == 'prepare' else verify()
