"""Read workbook cell values without executing formulas or document instructions."""
import csv
from pathlib import Path
import posixpath
import zipfile
from xml.etree import ElementTree as ET

NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
REL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'


def read_sheets(path):
    with zipfile.ZipFile(path) as archive:
        shared = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            shared = [''.join(t.text or '' for t in node.findall('.//m:t', NS))
                      for node in ET.fromstring(archive.read('xl/sharedStrings.xml')).findall('m:si', NS)]
        targets = {node.attrib['Id']: node.attrib['Target'] for node in
                   ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))}
        workbook = ET.fromstring(archive.read('xl/workbook.xml'))
        for sheet in workbook.findall('m:sheets/m:sheet', NS):
            target = targets[sheet.attrib[f'{{{REL}}}id']]
            member = target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/' + target)
            document = ET.fromstring(archive.read(member))
            rows = []
            for row in document.findall('.//m:sheetData/m:row', NS):
                cells = {}
                for cell in row.findall('m:c', NS):
                    letters = ''.join(c for c in cell.attrib['r'] if c.isalpha())
                    column = 0
                    for c in letters:
                        column = column * 26 + ord(c) - ord('A') + 1
                    value = cell.find('m:v', NS)
                    if cell.attrib.get('t') == 'inlineStr':
                        text = ''.join(t.text or '' for t in cell.findall('.//m:t', NS))
                    elif value is None:
                        text = ''
                    elif cell.attrib.get('t') == 's':
                        text = shared[int(value.text)]
                    else:
                        text = value.text or ''
                    cells[column-1] = text
                rows.append(cells)
            width = max((max(row, default=-1) for row in rows), default=-1) + 1
            yield sheet.attrib['name'], [[row.get(i, '') for i in range(width)] for row in rows]


SHEET_DESCRIPTIONS = {
    'SupplementaryTable2': 'clinical_sleep_activity_correlations',
    'SupplementaryTable3': 'responder_neural_features',
    'SupplementaryTable4': 'nbu_neural_features_by_visit',
    'SupplementaryTable5': 'speech_valence_arousal_dominance',
    'SupplementaryTable6': 'sleep_stage_durations',
    'SupplementaryTable7': 'sleep_spindle_center_frequencies',
    'SupplementaryTable8': 'sleep_spindle_densities',
}


def export_references(workbook, output):
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in read_sheets(workbook):
        filename = f'workbook_reference_{name.lower()}_{SHEET_DESCRIPTIONS[name]}.csv'
        with (output / filename).open('w', newline='') as file:
            csv.writer(file).writerows(rows)
