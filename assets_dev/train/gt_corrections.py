"""공용 값 정답 보정. 원본 주석은 보존하고 검수한 행만 덮어쓴다."""
import hashlib
import json
from pathlib import Path

REGISTRY = Path(__file__).with_suffix('.jsonl')
_UNSET = object()


def normalize(value):
    text = str(value).strip()
    return int(text) if text.lstrip('-').isdigit() else text


def load_corrections(path=REGISTRY):
    records = {}
    if not path.exists():
        return records
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cid = row['id']
        if cid in records or not str(row['corrected']).strip():
            raise ValueError(f'Duplicate or empty GT correction: {cid}')
        records[cid] = row
    return records


def resolve_reading(cid, delivered, records, image, *, source_value=_UNSET):
    """Reject unknown source disagreements and corrections bound to another image.

    Both original and vendor_original are accepted as pre-correction values:
    labels.jsonl may already contain the verified value on another machine.
    """
    delivered = normalize(delivered)
    correction = records.get(cid)
    if correction is None:
        if source_value is not _UNSET and normalize(source_value) != delivered:
            raise ValueError(f'Unregistered GT mismatch: {cid}: source={source_value}, label={delivered}')
        return delivered
    allowed = {normalize(correction[k]) for k in ('original', 'vendor_original', 'corrected')
               if k in correction}
    if delivered not in allowed or (source_value is not _UNSET and normalize(source_value) not in allowed):
        raise ValueError(f'GT correction does not cover source values: {cid}')
    expected = correction.get('image_sha256')
    if expected and hashlib.sha256(Path(image).read_bytes()).hexdigest() != expected:
        raise ValueError(f'GT correction image hash mismatch: {cid}')
    return normalize(correction['corrected'])
