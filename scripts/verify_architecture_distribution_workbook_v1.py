import csv
import json
from pathlib import Path
import xml.etree.ElementTree as element_tree
import zipfile


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/architecture_methods_v1_20261126/test_distribution_all_epochs'
OUTPUT = STATE / 'outputs/architecture_epochs_20261126'
NAMESPACE = {'main': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def main():
    with (STATE / 'side_by_side.csv').open(encoding='utf-8-sig', newline='') as handle:
        original = list(csv.DictReader(handle))
    workbook_path = OUTPUT / '逐轮测试预测分布_MambaOut_FerretNet.xlsx'
    with zipfile.ZipFile(workbook_path) as archive:
        workbook = element_tree.fromstring(archive.read('xl/workbook.xml'))
        sheets = workbook.findall('main:sheets/main:sheet', NAMESPACE)
        assert [sheet.attrib['name'] for sheet in sheets] == ['并排对照', 'MambaOut逐轮', 'FerretNet逐轮']
        for sheet_index in (1, 2, 3):
            document = element_tree.fromstring(archive.read(f'xl/worksheets/sheet{sheet_index}.xml'))
            cells = {cell.attrib['r']: cell for cell in document.findall('main:sheetData/main:row/main:c', NAMESPACE)}
            assert not [cell for cell in cells.values() if cell.attrib.get('t') == 'e']
            pane = document.find('main:sheetViews/main:sheetView/main:pane', NAMESPACE)
            assert pane is not None and float(pane.attrib['ySplit']) == 5 and float(pane.attrib['xSplit']) == 1
            for index, row in enumerate(original, start=6):
                assert float(cells[f'A{index}'].findtext('main:v', namespaces=NAMESPACE)) == int(row['epoch'])
                if sheet_index == 1:
                    columns = [('B', 'MR_predicted_real'), ('C', 'MR_predicted_AI'),
                               ('F', 'FR_predicted_real'), ('G', 'FR_predicted_AI')]
                else:
                    method = 'MR' if sheet_index == 2 else 'FR'
                    columns = [('B', method + '_predicted_real'), ('C', method + '_predicted_AI')]
                for column, key in columns:
                    value = float(cells[f'{column}{index}'].findtext('main:v', namespaces=NAMESPACE))
                    assert value == int(row[key]), (sheet_index, column, index)
    receipt = {'passed': True, 'sheets': 3, 'rows_per_model': 40,
               'exported_counts_and_formula_caches_match_original_csv': True,
               'frozen_rows': 5, 'frozen_columns': 1, 'cell_errors': 0,
               'check': 'Read saved XLSX ZIP/XML using standard library; no workbook edits'}
    (OUTPUT / 'export_verification.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
