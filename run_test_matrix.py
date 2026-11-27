#!/usr/bin/env python3
"""Execute the 12 supplied API test scenarios against the running local API.

Run this only after LOCAL_API_TOKEN is set, server.py is running and
integrate_tasks.py has produced Processed_Tasks_50.csv. Every observed result
comes from a request sent during this run; nothing is pre-filled.

Writes (next to Processed_Tasks_50.csv):
* API_Test_Matrix_Completed.csv - the 12-case matrix from TEST_SCENARIOS
* API_Test_Attempts_Log.csv     - every HTTP attempt made by these tests
"""
import csv
import json
import statistics

from integrate_tasks import (
    ATTEMPT_LOG_FILE,
    LOG_COLUMNS,
    OUTPUT_FILE,
    ROOT,
    ClassifierError,
    build_request_body,
    classify_task,
    load_output_columns,
    load_settings,
    load_taxonomy,
    parse_success,
    post_once,
    read_pending_tasks,
    utc_now,
    write_csv_atomic,
)

MATRIX_SOURCE = ROOT / 'TEST_SCENARIOS' / 'API_Test_Matrix.csv'
MATRIX_OUTPUT = ROOT / 'API_Test_Matrix_Completed.csv'
TEST_LOG_OUTPUT = ROOT / 'API_Test_Attempts_Log.csv'
TEST_LOG_COLUMNS = ['Test_ID'] + LOG_COLUMNS
# Text files scanned by TC-11 for accidental credential leakage.
SCAN_SUFFIXES = {'.py', '.csv', '.txt', '.md', '.jsonl', '.example', '.tmp'}
SCAN_ROOTS = [ROOT, ROOT / 'INTEGRATION_STARTER', ROOT / 'LOCAL_GPT_API']


def send(settings, body_bytes, extra_headers=None, auth=True, override=None):
    """Send one raw request; return (timestamp, response dict or None, error_code)."""
    active = dict(settings, **(override or {}))
    timestamp = utc_now()
    try:
        response = post_once(active, body_bytes, extra_headers, auth=auth)
    except ClassifierError as exc:
        return timestamp, {'status': '', 'body': '', 'retry_after': None,
                           'latency_ms': exc.latency_ms}, exc.code
    return timestamp, response, ''


def record(test_id, attempts, status, latency, error_code, timestamp, notes):
    """Append one HTTP attempt to the test attempt log, numbered within its own test case."""
    attempt_number = sum(1 for row in attempts if row['Test_ID'] == test_id) + 1
    attempts.append({
        'Test_ID': test_id,
        'Task_ID': 'JR-001',
        'Attempt': attempt_number,
        'HTTP_Status': status,
        'Latency_ms': latency,
        'Error_Code': error_code,
        'Timestamp_UTC': timestamp,
        'Notes': notes,
    })


def http_check(test_id, attempts, settings, body_bytes, expected_status, expected_code,
               extra_headers=None, auth=True, override=None):
    """Send one request and check the status and error code; return (ok, observed, timestamp)."""
    timestamp, response, transport_error = send(settings, body_bytes, extra_headers,
                                                auth=auth, override=override)
    status = response['status']
    error_code = transport_error or ''
    if not transport_error:
        try:
            error_code = json.loads(response['body']).get('error', {}).get('code', '')
        except (ValueError, AttributeError):
            error_code = ''
    ok = status == expected_status and error_code == expected_code
    observed = f'HTTP {status} {error_code}'.strip()
    record(test_id, attempts, status, response['latency_ms'], error_code, timestamp,
           f'expected HTTP {expected_status} {expected_code}')
    return ok, observed, timestamp


def scan_for_secret(secret):
    """Return the files (under the scanned roots) that contain the token value or a Bearer header."""
    hits = []
    needles = [secret.encode('utf-8'), ('Bearer ' + secret).encode('utf-8')]
    for folder in SCAN_ROOTS:
        if not folder.exists():
            continue
        for path in folder.glob('*'):
            if path.is_file() and path.suffix.lower() in SCAN_SUFFIXES:
                data = path.read_bytes()
                if any(needle in data for needle in needles):
                    hits.append(path.name)
    return hits


def summarise_latency(log_rows):
    """Return (count, success, failed, median_ms, max_ms) from client-measured attempt rows."""
    # Rows read back from CSV hold strings, so latency values are converted to int here.
    measured = [int(row['Latency_ms']) for row in log_rows if str(row['Latency_ms']).strip() != '']
    succeeded = sum(1 for row in log_rows if str(row.get('Notes', '')) == 'classified')
    failed = len(log_rows) - succeeded
    if not measured:
        return len(log_rows), succeeded, failed, None, None
    return len(log_rows), succeeded, failed, statistics.median(measured), max(measured)


def run_cases():
    """Run TC-01 to TC-12 in order and return (matrix_rows, test_attempts)."""
    settings = load_settings()
    taxonomy = load_taxonomy()
    tasks = read_pending_tasks()
    probe = tasks[0]  # JR-001 is the representative valid request.
    valid_body = json.dumps(build_request_body(probe)).encode('utf-8')
    attempts = []
    results = {}

    # TC-01: a valid task returns HTTP 200 with an approved category.
    timestamp, response, transport_error = send(settings, valid_body)
    category = ''
    if not transport_error and response['status'] == 200:
        try:
            category = parse_success(response['body'], taxonomy)[0]
        except ClassifierError:
            category = ''
    record('TC-01', attempts, response['status'], response['latency_ms'], transport_error,
           timestamp, 'valid JR-001 request')
    results['TC-01'] = (bool(category), f'HTTP {response["status"]} category={category or "NONE"}',
                        timestamp, '')

    # TC-02 / TC-03: missing and incorrect tokens must both return HTTP 401.
    ok, observed, timestamp = http_check('TC-02', attempts, settings, valid_body, 401,
                                         'AUTH_FAILED', auth=False)
    results['TC-02'] = (ok, observed, timestamp, 'no Authorization header sent')
    ok, observed, timestamp = http_check('TC-03', attempts, settings, valid_body, 401,
                                         'AUTH_FAILED',
                                         override={'token': 'incorrect-token-000000'})
    results['TC-03'] = (ok, observed, timestamp, 'wrong token value; not logged')

    # TC-04: malformed JSON body returns HTTP 400.
    ok, observed, timestamp = http_check('TC-04', attempts, settings, b'{"model": "local-gpt-classifier", "messages": [',
                                         400, 'BAD_JSON')
    results['TC-04'] = (ok, observed, timestamp, 'truncated JSON body')

    # TC-05: unsupported model returns HTTP 422.
    unsupported = json.dumps({'model': 'unsupported-model', 'messages': [
        {'role': 'user', 'content': 'test'}]}).encode('utf-8')
    ok, observed, timestamp = http_check('TC-05', attempts, settings, unsupported, 422,
                                         'INVALID_REQUEST')
    results['TC-05'] = (ok, observed, timestamp, 'model not local-gpt-classifier')

    # TC-06: empty user message returns HTTP 422.
    empty = json.dumps({'model': 'local-gpt-classifier', 'messages': [
        {'role': 'user', 'content': '   '}]}).encode('utf-8')
    ok, observed, timestamp = http_check('TC-06', attempts, settings, empty, 422,
                                         'INVALID_REQUEST')
    results['TC-06'] = (ok, observed, timestamp, 'whitespace-only user content')

    # TC-07: rate limit scenario. The client must retry up to GPT_MAX_RETRIES times
    # and then record RATE_LIMITED as an ERROR, never as a success.
    rate_attempts = []
    timestamp = utc_now()
    row = classify_task(probe, settings, taxonomy, rate_attempts,
                        extra_headers={'X-Test-Scenario': 'rate_limit'})
    for number, attempt in enumerate(rate_attempts, start=1):
        attempts.append(dict(attempt, Test_ID='TC-07', Attempt=number))
    expected_attempts = settings['max_retries'] + 1
    ok = (len(rate_attempts) == expected_attempts
          and all(str(a['HTTP_Status']) == '429' for a in rate_attempts)
          and row['API_Status'] == 'ERROR' and row['Error_Code'] == 'RATE_LIMITED')
    observed = (f"{len(rate_attempts)} attempts, all HTTP 429; final {row['API_Status']} "
                f"{row['Error_Code']}")
    results['TC-07'] = (ok, observed, timestamp,
                        f"bounded retry, GPT_MAX_RETRIES={settings['max_retries']}")

    # TC-08: timeout scenario. The client must record TIMEOUT and then keep working.
    timeout_attempts = []
    timestamp = utc_now()
    row = classify_task(probe, settings, taxonomy, timeout_attempts,
                        extra_headers={'X-Test-Scenario': 'timeout'})
    for number, attempt in enumerate(timeout_attempts, start=1):
        attempts.append(dict(attempt, Test_ID='TC-08', Attempt=number))
    follow_up_ts, follow_up, follow_error = send(settings, valid_body)
    follow_ok = not follow_error and follow_up['status'] == 200
    ok = row['API_Status'] == 'ERROR' and row['Error_Code'] == 'TIMEOUT' and follow_ok
    observed = (f"{row['API_Status']} {row['Error_Code']} after {row['Latency_ms']} ms; "
                f"next request HTTP {follow_up['status']}")
    record('TC-08', attempts, follow_up['status'], follow_up['latency_ms'], follow_error,
           follow_up_ts, 'follow-up valid request after timeout')
    results['TC-08'] = (ok, observed, timestamp, 'client timeout set by GPT_REQUEST_TIMEOUT_SECONDS')

    # TC-09 to TC-12 read the outputs produced by integrate_tasks.py.
    timestamp = utc_now()
    try:
        with OUTPUT_FILE.open(encoding='utf-8', newline='') as file:
            output_rows = list(csv.DictReader(file))
    except OSError:
        output_rows = []
    source_ids = {task['Task_ID'] for task in tasks}
    output_ids = [row['Task_ID'] for row in output_rows]
    ok = len(output_ids) == 50 and len(set(output_ids)) == 50 and set(output_ids) == source_ids
    results['TC-09'] = (ok, f'{len(output_ids)} rows, {len(set(output_ids))} unique IDs, '
                            f'match source={set(output_ids) == source_ids}', timestamp, '')

    timestamp = utc_now()
    with OUTPUT_FILE.open(encoding='utf-8', newline='') as file:
        header = next(csv.reader(file))
    expected_header = load_output_columns()
    ok = header == expected_header and len(header) == 9
    results['TC-10'] = (ok, f'{len(header)} headers: {",".join(header)}', timestamp, '')

    timestamp = utc_now()
    hits = scan_for_secret(settings['token'])
    ok = not hits
    results['TC-11'] = (ok, 'no token or Bearer value found' if ok else f'found in: {hits}',
                        timestamp, 'scanned CSV, Python, Markdown, text and JSONL files')

    timestamp = utc_now()
    with ATTEMPT_LOG_FILE.open(encoding='utf-8', newline='') as file:
        batch_rows = list(csv.DictReader(file))
    batch_count, batch_ok, batch_fail, median_ms, max_ms = summarise_latency(batch_rows)
    ok = batch_count > 0 and median_ms is not None
    observed = (f'batch attempts={batch_count} succeeded={batch_ok} failed={batch_fail} '
                f'median={median_ms}ms max={max_ms}ms')
    results['TC-12'] = (ok, observed, timestamp, 'from API_Response_Log.csv batch attempts')

    return results, attempts, settings


def main():
    """Run all cases, write the completed matrix and attempt log, and print a short report."""
    results, attempts, settings = run_cases()
    with MATRIX_SOURCE.open(encoding='utf-8', newline='') as file:
        source_rows = list(csv.DictReader(file))

    matrix_rows = []
    for row in source_rows:
        ok, observed, timestamp, notes = results[row['Test_ID']]
        matrix_rows.append({
            'Test_ID': row['Test_ID'],
            'Case': row['Case'],
            'Expected_Result': row['Expected_Result'],
            'Observed_Result': f"{'PASS' if ok else 'FAIL'}: {observed}",
            'Timestamp_UTC': timestamp,
            'Notes': notes,
        })

    write_csv_atomic(MATRIX_OUTPUT, list(source_rows[0].keys()), matrix_rows)
    write_csv_atomic(TEST_LOG_OUTPUT, TEST_LOG_COLUMNS, attempts)
    for row in matrix_rows:
        print(f"{row['Test_ID']}  {row['Observed_Result']}")
    passed = sum(1 for row in matrix_rows if row['Observed_Result'].startswith('PASS'))
    print(f'{passed}/{len(matrix_rows)} test cases passed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
