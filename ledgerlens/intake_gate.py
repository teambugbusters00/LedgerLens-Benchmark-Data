"""Conservative, offline readiness checks for a lender integration. No credit decision."""
from dataclasses import dataclass
from typing import Mapping, Iterable


@dataclass(frozen=True)
class Gate:
    state: str
    reasons: tuple[str, ...]


def document_gate(documents: Iterable[Mapping], expected_ids: Iterable[str], *, mode='underwriter') -> Gate:
    expected = set(expected_ids)
    if not expected or mode not in {'underwriter', 'capture'}:
        return Gate('review', ('invalid or empty expected document set',))
    docs = list(documents)
    by_id = {}
    issues, pending = [], []
    for doc in docs:
        ident = doc.get('id')
        if ident is None or str(ident) in by_id:
            issues.append('missing or duplicate document identity')
            continue
        by_id[str(ident)] = doc
    for ident in sorted(expected):
        d = by_id.get(ident)
        if d is None:
            issues.append(f'{ident}: missing document')
            continue
        status = d.get('status')
        if d.get('hold'):
            issues.append(f'{ident}: document held for review')
        elif status in {'awaiting', 'pending', 'processing'}:
            pending.append(ident)
        elif status != ('verified' if mode == 'underwriter' else 'completed'):
            issues.append(f'{ident}: non-ready status {status}')
        elif mode == 'capture' and not isinstance(d.get('result'), Mapping):
            issues.append(f'{ident}: missing normalized result')
    if issues:
        return Gate('review', tuple(issues))
    if pending:
        return Gate('pending', tuple(pending))
    return Gate('ready_for_evidence_review', ())


def memo_gate(status: Mapping) -> Gate:
    if status.get('last_run_status') == 'failed':
        return Gate('review', ('memo generation failed',))
    if status.get('synthesis_in_progress') is True:
        return Gate('pending', ('memo generation in progress',))
    if status.get('is_stale') is not False:
        return Gate('review', ('memo freshness not confirmed',))
    if status.get('last_run_status') not in {'completed', 'succeeded'}:
        return Gate('review', ('memo completion not confirmed',))
    return Gate('ready_for_evidence_review', ())
