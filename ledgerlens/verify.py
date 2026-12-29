"""Deterministic running-balance check; never invent missing values."""
from decimal import Decimal, InvalidOperation


def money(value):
    if value is None or isinstance(value, (bool, float)):
        raise ValueError('Missing or inexact money value')
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError('Invalid money value') from exc
    if not result.is_finite() or result != result.quantize(Decimal('0.01')):
        raise ValueError('Money must be finite and cent-exact')
    return result


def verify_statement(opening, rows, closing):
    """Rows require amount, direction, running balance and a source evidence ID."""
    balance = money(opening)
    issues = []
    used = set()
    for i, row in enumerate(rows):
        try:
            amount, observed = money(row.get('amount')), money(row.get('balance'))
            direction = row.get('direction')
            evidence = row.get('evidence_id')
            if not isinstance(evidence, str) or not evidence.strip() or evidence in used:
                raise ValueError('Missing or reused evidence ID')
            if amount < 0 or direction not in ('credit', 'debit'):
                raise ValueError('Invalid amount or direction')
            used.add(evidence)
        except ValueError as exc:
            issues.append({'row': i, 'issue': str(exc)})
            balance = None
            continue
        if balance is not None:
            expected = balance + (amount if direction == 'credit' else -amount)
            if expected != observed:
                issues.append({'row': i, 'issue': 'running balance mismatch', 'expected': str(expected), 'observed': str(observed)})
        balance = observed
    if balance is None or balance != money(closing):
        issues.append({'row': None, 'issue': 'closing balance mismatch or unknown'})
    return {'status': 'review' if issues else 'consistent', 'issues': issues}
