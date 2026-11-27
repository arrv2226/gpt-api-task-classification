#!/usr/bin/env python3
"""Validate Processed_Tasks_50.csv against the source dataset and approved taxonomy.

Checks: exact nine-column schema, 50 unique Task_IDs matching the source,
allowed category values (case-sensitive), route consistent with the taxonomy,
two-decimal confidence in 0.00-1.00, blank category/route/confidence on ERROR
rows, and consistent categories for tasks that share the same request title.

Writes Configuration_Discrepancy_Log.csv listing every issue found (or a single
NONE row when the checks pass).
"""
import csv
from collections import defaultdict

from integrate_tasks import OUTPUT_FILE, ROOT, load_output_columns, load_taxonomy, read_pending_tasks

DISCREPANCY_FILE = ROOT / 'Configuration_Discrepancy_Log.csv'
DISCREPANCY_COLUMNS = ['Issue_ID', 'Test_ID', 'Issue', 'Observed_Behavior',
                       'Expected_Behavior', 'Resolution', 'Status']

# Analyst cross-check: the request category implied by each source Task_Title.
# Used only to flag disagreement; the classifier's answer is what gets recorded.
EXPECTED_BY_TITLE = {
    'Customer requests a replacement for damaged packaging on delivered order': 'SUPPORT',
    'Invoice amount does not match the agreed monthly subscription': 'BILLING',
    'User cannot sign into the account after a password reset': 'ACCESS',
    'Prospect requests a team plan quotation and onboarding details': 'SALES',
    'Dashboard export fails when generating the monthly analytics report': 'TECHNICAL',
    'Customer asks to update their preferred support language': 'SUPPORT',
    'Customer requests clarification about a renewal charge': 'BILLING',
    'Two-factor authentication code is not accepted': 'ACCESS',
    'Business asks for enterprise features and volume limits': 'SALES',
    'Integration webhook events are not shown in activity log': 'TECHNICAL',
}


def read_rows(path):
    """Return (header, rows) for a CSV file."""
    with path.open(encoding='utf-8', newline='') as file:
        reader = csv.reader(file)
        header = next(reader)
        rows = [dict(zip(header, row)) for row in reader]
    return header, rows


def validate():
    """Run all checks and return a list of issue dicts (empty when everything passes)."""
    issues = []

    def add(test_id, issue, observed, expected, resolution='Not resolved; reported only'):
        issues.append({
            'Issue_ID': f'DL-{len(issues) + 1:03d}',
            'Test_ID': test_id,
            'Issue': issue,
            'Observed_Behavior': observed,
            'Expected_Behavior': expected,
            'Resolution': resolution,
            'Status': 'OPEN',
        })

    taxonomy = load_taxonomy()
    tasks = read_pending_tasks()
    source = {task['Task_ID']: task for task in tasks}
    header, rows = read_rows(OUTPUT_FILE)

    if header != load_output_columns():
        add('TC-10', 'Output header differs from schema', ','.join(header),
            ','.join(load_output_columns()))

    ids = [row['Task_ID'] for row in rows]
    if len(rows) != 50 or len(set(ids)) != 50 or set(ids) != set(source):
        add('TC-09', 'Output does not hold exactly the 50 source Task_IDs once each',
            f'{len(rows)} rows, {len(set(ids))} unique', '50 rows, 50 unique source IDs')

    confidences = set()
    for row in rows:
        task_id = row['Task_ID']
        if row['API_Status'] == 'SUCCESS':
            category = row['Category']
            if category not in taxonomy:
                add('TC-01', f'{task_id} category not in taxonomy', category,
                    'One of the five approved categories')
                continue
            if row['Response_Route'] != taxonomy[category]:
                add('TC-01', f'{task_id} route does not match taxonomy',
                    row['Response_Route'], taxonomy[category])
            if len(row['Confidence']) != 4 or not 0 <= float(row['Confidence']) <= 1:
                add('TC-01', f'{task_id} confidence not in 0.00-1.00 format',
                    row['Confidence'], 'Decimal 0.00-1.00')
            confidences.add(row['Confidence'])
            expected = EXPECTED_BY_TITLE[source[task_id]['Task_Title']]
            if category != expected:
                add('TC-01', f'{task_id} category differs from the analyst cross-check',
                    category, expected)
        elif row['API_Status'] == 'ERROR':
            if row['Category'] or row['Response_Route'] or row['Confidence']:
                add('TC-01', f'{task_id} ERROR row carries classification values',
                    f"{row['Category']}/{row['Response_Route']}/{row['Confidence']}",
                    'Blank category, route and confidence')
            if not row['Error_Code']:
                add('TC-01', f'{task_id} ERROR row has no Error_Code', 'blank', 'Error code')
        else:
            add('TC-01', f'{task_id} has an API_Status other than SUCCESS/ERROR',
                row['API_Status'], 'SUCCESS or ERROR')

    # Tasks sharing a title must receive the same category.
    by_title = defaultdict(set)
    for row in rows:
        if row['API_Status'] == 'SUCCESS':
            by_title[source[row['Task_ID']]['Task_Title']].add(row['Category'])
    for title, categories in by_title.items():
        if len(categories) > 1:
            add('TC-09', f'Inconsistent categories for one request title: {title}',
                '/'.join(sorted(categories)), 'Single category per title')

    if len(confidences) == 1:
        add('TC-01', 'Confidence is identical for every classification',
            f'All SUCCESS rows report {next(iter(confidences))}',
            'Per-request confidence reflecting each classification',
            'Documented as a limitation of the supplied local service; not modified')
    return issues


def main():
    """Validate the output, write the discrepancy log and print the findings."""
    issues = validate()
    if not issues:
        issues_to_write = [{'Issue_ID': 'NONE', 'Test_ID': '', 'Issue': 'NONE',
                            'Observed_Behavior': 'All validation checks passed',
                            'Expected_Behavior': '', 'Resolution': '', 'Status': 'CLOSED'}]
    else:
        issues_to_write = issues
    with DISCREPANCY_FILE.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=DISCREPANCY_COLUMNS)
        writer.writeheader()
        writer.writerows(issues_to_write)
    print(f'Validation issues: {len(issues)}  (see {DISCREPANCY_FILE.name})')
    for issue in issues:
        print(f"{issue['Issue_ID']} [{issue['Test_ID']}] {issue['Issue']}: "
              f"observed={issue['Observed_Behavior']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
