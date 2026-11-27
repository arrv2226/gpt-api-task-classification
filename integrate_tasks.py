#!/usr/bin/env python3
"""Jyoti Rao task categorization integration for the local GPT-compatible API.

Reads the 50 pending tasks, sends one authenticated chat-completion request per
task to the local classifier, validates each response against the approved
taxonomy, and writes:

* Processed_Tasks_50.csv  - exact nine-column schema from Processed_Output_Schema.csv
* API_Response_Log.csv    - one row per HTTP attempt (status, latency, error code)

Requires Python 3.9+ and the standard library only. No secret values are
hard-coded, printed or written to any file produced by this script.

Environment variables:
    LOCAL_API_TOKEN              Bearer token, at least 12 characters. Required.
    GPT_API_BASE_URL             Chat-completions URL.
                                 Default: http://127.0.0.1:8765/v1/chat/completions
    GPT_REQUEST_TIMEOUT_SECONDS  Client-side timeout per HTTP request. Default: 2.
    GPT_MAX_RETRIES              Bounded retries after HTTP 429 only. Default: 2.
    GPT_RETRY_BACKOFF_SECONDS    Base wait used when Retry-After is absent. Default: 1.
"""
import argparse
import csv
import json
import os
import socket
import statistics
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# ROOT is the INPUT_FILES folder: this file lives in INPUT_FILES/INTEGRATION_STARTER.
ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DIR = ROOT / 'REFERENCE_DATA'
TASKS_FILE = REFERENCE_DIR / 'Pending_Tasks_50.csv'
TAXONOMY_FILE = REFERENCE_DIR / 'Category_Taxonomy.csv'
SCHEMA_FILE = REFERENCE_DIR / 'Processed_Output_Schema.csv'
OUTPUT_FILE = ROOT / 'Processed_Tasks_50.csv'
ATTEMPT_LOG_FILE = ROOT / 'API_Response_Log.csv'

# Column order of the attempt log matches REPORT_TEMPLATES/API_Response_Log_Template.csv.
LOG_COLUMNS = ['Task_ID', 'Attempt', 'HTTP_Status', 'Latency_ms',
               'Error_Code', 'Timestamp_UTC', 'Notes']

DEFAULT_API_URL = 'http://127.0.0.1:8765/v1/chat/completions'
MODEL_NAME = 'local-gpt-classifier'
SYSTEM_PROMPT = 'Classify the operational request'
MIN_TOKEN_LENGTH = 12
MAX_RETRY_WAIT_SECONDS = 5.0  # Upper bound on any single 429 wait, whatever Retry-After says.

# Error codes used when the server body does not supply one.
DEFAULT_HTTP_ERROR_CODES = {
    400: 'BAD_JSON',
    401: 'AUTH_FAILED',
    422: 'INVALID_REQUEST',
    429: 'RATE_LIMITED',
}


class ClassifierError(Exception):
    """A request or response that cannot produce a valid classification."""

    def __init__(self, code, detail='', latency_ms=0):
        super().__init__(code)
        self.code = code
        self.detail = detail
        self.latency_ms = latency_ms


def utc_now():
    """Return the current UTC time as ISO-8601 with a trailing Z."""
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def elapsed_ms(started):
    """Return whole milliseconds elapsed since a time.perf_counter() reading."""
    return round((time.perf_counter() - started) * 1000)


def load_settings():
    """Read configuration from environment variables and fail fast without a valid token.

    The token value is never printed; the error message only names the variable.
    """
    token = os.environ.get('LOCAL_API_TOKEN', '')
    if len(token) < MIN_TOKEN_LENGTH:
        raise SystemExit('LOCAL_API_TOKEN must be set to at least 12 characters (value not shown).')
    return {
        'token': token,
        'url': os.environ.get('GPT_API_BASE_URL', DEFAULT_API_URL),
        'timeout': float(os.environ.get('GPT_REQUEST_TIMEOUT_SECONDS', '2')),
        'max_retries': int(os.environ.get('GPT_MAX_RETRIES', '2')),
        'backoff': float(os.environ.get('GPT_RETRY_BACKOFF_SECONDS', '1')),
    }


def read_pending_tasks():
    """Load supplied pending tasks without altering their identifiers."""
    with TASKS_FILE.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def load_taxonomy():
    """Return {category: response_route} from the approved taxonomy (case-sensitive keys)."""
    with TAXONOMY_FILE.open(encoding='utf-8', newline='') as file:
        return {row['Category']: row['Response_Route'] for row in csv.DictReader(file)}


def load_output_columns():
    """Return the nine output column names exactly as written in the supplied schema."""
    with SCHEMA_FILE.open(encoding='utf-8', newline='') as file:
        return next(csv.reader(file))


def build_request_body(task):
    """Map source task fields into the GPT-compatible chat-completion request.

    Task_Title and Task_Text form the single user message. Task_ID, region,
    channel and priority are deliberately not sent to the classifier.
    """
    user_content = f"{task['Task_Title'].strip()}\n{task['Task_Text'].strip()}"
    return {
        'model': MODEL_NAME,
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': user_content},
        ],
        'temperature': 0,
    }


def post_once(settings, body_bytes, extra_headers=None, auth=True):
    """Send exactly one HTTP POST to the classifier endpoint.

    Returns a dict with 'status', 'body', 'retry_after' and 'latency_ms'. HTTP
    error statuses (400/401/422/429) are returned, not raised, so the caller can
    record them. Timeouts and connection failures raise ClassifierError.

    Latency is the client-side round trip measured with perf_counter around the
    complete request, including reading the response body.
    """
    headers = {'Content-Type': 'application/json; charset=utf-8'}
    if auth:
        # Bearer token from the environment; never logged or written to disk.
        headers['Authorization'] = 'Bearer ' + settings['token']
    if extra_headers:
        headers.update(extra_headers)
    request = urllib.request.Request(settings['url'], data=body_bytes,
                                     headers=headers, method='POST')
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=settings['timeout']) as response:
            status = response.status
            raw = response.read()
            retry_after = None
    except urllib.error.HTTPError as exc:
        # Non-2xx responses: keep status, body and Retry-After for the caller.
        status = exc.code
        raw = exc.read()
        retry_after = exc.headers.get('Retry-After')
    except urllib.error.URLError as exc:
        latency = elapsed_ms(started)
        if isinstance(exc.reason, (socket.timeout, TimeoutError)):
            raise ClassifierError('TIMEOUT', 'client timeout', latency) from exc
        raise ClassifierError('CONNECTION_ERROR', 'endpoint unreachable', latency) from exc
    except (socket.timeout, TimeoutError) as exc:
        raise ClassifierError('TIMEOUT', 'client timeout while reading', elapsed_ms(started)) from exc
    return {
        'status': status,
        'body': raw.decode('utf-8', errors='replace'),
        'retry_after': retry_after,
        'latency_ms': elapsed_ms(started),
    }


def parse_success(body, taxonomy):
    """Parse a HTTP 200 body and return (category, route, confidence, model).

    Expected: choices[0].message.content is a JSON object holding 'category'
    (exact approved taxonomy value) and 'confidence' (number from 0 to 1).
    Anything else raises ClassifierError so it is never recorded as a success.
    """
    try:
        payload = json.loads(body)
        content = payload['choices'][0]['message']['content']
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ClassifierError('MALFORMED_RESPONSE', 'unexpected response envelope') from exc
    if not isinstance(content, str):
        raise ClassifierError('MALFORMED_RESPONSE', 'message content is not a string')
    try:
        decision = json.loads(content)
    except ValueError as exc:
        raise ClassifierError('MALFORMED_RESPONSE', 'message content is not JSON') from exc
    if not isinstance(decision, dict):
        raise ClassifierError('MALFORMED_RESPONSE', 'message content is not a JSON object')

    category = decision.get('category')
    if not isinstance(category, str) or category not in taxonomy:
        raise ClassifierError('INVALID_CATEGORY', 'category is not in the approved taxonomy')

    confidence = decision.get('confidence')
    if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
            or not 0 <= confidence <= 1):
        raise ClassifierError('INVALID_CONFIDENCE', 'confidence is outside 0.00-1.00')

    model = payload.get('model') if isinstance(payload.get('model'), str) else MODEL_NAME
    return category, taxonomy[category], f'{confidence:.2f}', model


def server_error_code(body, status):
    """Return the error code from the server's JSON error body, else a default for the status."""
    try:
        code = json.loads(body)['error']['code']
        if isinstance(code, str) and code:
            return code
    except (ValueError, KeyError, TypeError):
        pass
    return DEFAULT_HTTP_ERROR_CODES.get(status, f'HTTP_{status}')


def retry_wait_seconds(retry_after, base_backoff, attempt):
    """Return the bounded wait before retrying a 429.

    Uses the Retry-After header when it is numeric; otherwise exponential backoff
    from the base value. Waits are capped at MAX_RETRY_WAIT_SECONDS.
    """
    try:
        wait = float(retry_after)
    except (TypeError, ValueError):
        wait = base_backoff * (2 ** (attempt - 1))
    return max(0.0, min(wait, MAX_RETRY_WAIT_SECONDS))


def log_row(task_id, attempt, http_status, latency_ms, error_code, timestamp, notes):
    """Build one attempt-log row. Notes never contain request bodies or credentials."""
    return {
        'Task_ID': task_id,
        'Attempt': attempt,
        'HTTP_Status': http_status,
        'Latency_ms': latency_ms,
        'Error_Code': error_code,
        'Timestamp_UTC': timestamp,
        'Notes': notes,
    }


def classify_task(task, settings, taxonomy, attempt_log, extra_headers=None):
    """Classify one task and return its output row; every HTTP attempt goes into attempt_log.

    Only HTTP 429 is retried, up to GPT_MAX_RETRIES times. Timeouts, auth
    failures, validation failures and all other errors are recorded as ERROR
    immediately with a blank category, route and confidence.
    """
    task_id = task['Task_ID']
    body_bytes = json.dumps(build_request_body(task)).encode('utf-8')
    max_attempts = settings['max_retries'] + 1

    for attempt in range(1, max_attempts + 1):
        timestamp = utc_now()
        try:
            response = post_once(settings, body_bytes, extra_headers)
        except ClassifierError as exc:
            attempt_log.append(log_row(task_id, attempt, '', exc.latency_ms, exc.code,
                                       timestamp, exc.detail))
            return error_row(task_id, exc.code, exc.latency_ms)

        status = response['status']
        latency = response['latency_ms']

        if status == 200:
            try:
                category, route, confidence, model = parse_success(response['body'], taxonomy)
            except ClassifierError as exc:
                attempt_log.append(log_row(task_id, attempt, status, latency, exc.code,
                                           timestamp, exc.detail))
                return error_row(task_id, exc.code, latency, model_name=MODEL_NAME)
            attempt_log.append(log_row(task_id, attempt, status, latency, '', timestamp,
                                       'classified'))
            return {
                'Task_ID': task_id,
                'Category': category,
                'Response_Route': route,
                'Confidence': confidence,
                'Model_Name': model,
                'API_Status': 'SUCCESS',
                'Latency_ms': latency,
                'Processed_UTC': utc_now(),
                'Error_Code': '',
            }

        error_code = server_error_code(response['body'], status)
        if status == 429 and attempt < max_attempts:
            # Bounded retry: wait, then send the same request again.
            wait = retry_wait_seconds(response['retry_after'], settings['backoff'], attempt)
            attempt_log.append(log_row(task_id, attempt, status, latency, error_code,
                                       timestamp, f'retry after {wait:.2f}s'))
            time.sleep(wait)
            continue

        attempt_log.append(log_row(task_id, attempt, status, latency, error_code,
                                   timestamp, 'no retry for this status' if status != 429
                                   else 'retry budget exhausted'))
        return error_row(task_id, error_code, latency)

    # Not reached: the loop always returns on its final attempt.
    raise RuntimeError('retry loop exited without a result')


def error_row(task_id, error_code, latency_ms, model_name=MODEL_NAME):
    """Return an ERROR output row. Category, route and confidence stay blank by design."""
    return {
        'Task_ID': task_id,
        'Category': '',
        'Response_Route': '',
        'Confidence': '',
        'Model_Name': model_name,
        'API_Status': 'ERROR',
        'Latency_ms': latency_ms,
        'Processed_UTC': utc_now(),
        'Error_Code': error_code,
    }


def write_csv_atomic(path, columns, rows):
    """Write a CSV via a temporary file so a failed run never leaves a half-written output."""
    tmp_path = path.with_name(path.name + '.tmp')
    with tmp_path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, path)


def print_summary(output_rows, attempt_log):
    """Print counts and client-measured latency, using only values measured in this run."""
    succeeded = sum(1 for row in output_rows if row['API_Status'] == 'SUCCESS')
    failed = len(output_rows) - succeeded
    latencies = [row['Latency_ms'] for row in attempt_log if row['Latency_ms'] != '']
    print(f'Tasks processed: {len(output_rows)}  succeeded: {succeeded}  failed: {failed}')
    print(f'HTTP attempts: {len(attempt_log)}  retries (429): '
          f"{sum(1 for row in attempt_log if str(row['Notes']).startswith('retry'))}")
    if latencies:
        print(f'Attempt latency ms - median: {statistics.median(latencies):.1f}  '
              f'max: {max(latencies)}')


def run_batch():
    """Process all pending tasks and write the processed CSV plus the attempt log."""
    settings = load_settings()
    tasks = read_pending_tasks()
    taxonomy = load_taxonomy()
    columns = load_output_columns()

    attempt_log = []
    output_rows = []
    for task in tasks:
        # Production batch: no X-Test-Scenario header is ever sent here.
        output_rows.append(classify_task(task, settings, taxonomy, attempt_log))

    write_csv_atomic(OUTPUT_FILE, columns, output_rows)
    write_csv_atomic(ATTEMPT_LOG_FILE, LOG_COLUMNS, attempt_log)
    print(f'Wrote {OUTPUT_FILE.name} ({len(output_rows)} rows) and {ATTEMPT_LOG_FILE.name}.')
    print_summary(output_rows, attempt_log)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Jyoti Rao task categorization integration')
    parser.add_argument('--list-count', action='store_true', help='Show available task count')
    options = parser.parse_args()
    if options.list_count:
        print(len(read_pending_tasks()))
    else:
        raise SystemExit(run_batch())
