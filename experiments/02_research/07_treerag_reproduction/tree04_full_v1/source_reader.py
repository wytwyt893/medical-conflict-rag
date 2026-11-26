"""Full-corpus source reader with a manifest-bound local PMCID fallback.

Some original BioC files omit PMID. Use the existing, hashed source registry's
explicit BioC document ID, never a filename guess or a different article.
"""
from importlib import import_module
import json

C = import_module('experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.common')


def select_document(documents, *, pmid, released_id):
    matches = [d for d in documents if d.get('passages') and
        str(d['passages'][0].get('infons', {}).get('article-id_pmid')) == pmid]
    if len(matches) == 1:
        return matches[0], 'original_pmid'
    if len(matches) > 1:
        raise ValueError('Multiple original documents match PMID')
    fallback = [d for d in documents if d.get('id') == released_id]
    if len(fallback) != 1:
        raise ValueError('No unique explicit registry BioC document ID')
    doc = fallback[0]
    reported = {str(p.get('infons', {}).get('article-id_pmid')) for p in doc.get('passages', [])
                if p.get('infons', {}).get('article-id_pmid') is not None}
    if reported and reported != {pmid}:
        raise ValueError('Registry fallback conflicts with reported original PMID')
    return doc, 'manifest_bound_local_bioc_id_not_new_external_verification'


class FullSourceReader(C.U.A.OriginalSources):
    def __init__(self):
        super().__init__()
        base = C.ROOT / 'artifacts/data/derived/tempomed/preparation_v2'
        registry = base / 'sources/documents.jsonl'
        manifest = json.loads((base / 'manifest.json').read_text())
        if C.P.fingerprint(registry) != manifest['outputs']['sources/documents.jsonl']:
            raise ValueError('Existing source registry changed')
        self.registry = {r['document_id']: r for r in C.P.read_rows(registry)}
        self.fallbacks = []

    def passages(self, candidate):
        refs = candidate.structure_refs; key = candidate.source.document_id, refs['source_sha256']
        if key not in self.documents:
            row = self.registry.get(candidate.source.document_id)
            path = C.P.ROOT / C.U.A.E.resolve_legacy(refs['source_path'])
            if (row is None or row['source_sha256'] != refs['source_sha256']
                    or row['source_path'] != refs['source_path']
                    or C.P.fingerprint(path)['sha256'] != refs['source_sha256']):
                raise ValueError('Candidate/registry/original source identity mismatch')
            raw = json.loads(path.read_text()); collections = raw if isinstance(raw, list) else [raw]
            documents = [d for collection in collections for d in collection['documents']]
            doc, mode = select_document(documents, pmid=row['pmid'], released_id=row['bioc_document_id_as_released'])
            self.documents[key] = doc['passages']; self.files[str(path)] = C.P.record(path)
            if mode != 'original_pmid':
                self.fallbacks.append(dict(document_id=candidate.source.document_id,
                    bioc_document_id=row['bioc_document_id_as_released'], source_sha256=refs['source_sha256'], mode=mode))
        return key, self.documents[key]
