"""C-stage offline contracts. No model, labels, network or GPU imports."""
import hashlib
import importlib
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from medical_conflict_rag.model_ports import SUFF_SYSTEM_PROMPT, _messages
from medical_conflict_rag.adapters import strict_json, parse_verdict
from medical_conflict_rag.contracts import RawOutput

# Reuse the project's tested JSON Schema subset validator, not a second library.
schema_errors = importlib.import_module(
    'experiments.02_research.13_preselection_x2_repair.claim_interface').schema_errors

C2 = SUFF_SYSTEM_PROMPT + """
First consider the actual information requirements of this question, and compare the
reported conclusions together with their applicability conditions. Distinguish genuine
contradictions from different populations, interventions, comparators, outcomes, dates,
definitions, methods, complementary information, non-comparable findings and absent evidence.
Different statistical significance does not by itself imply opposite effects; a
non-significant finding is not proof of equivalence or absence of effect. Newer evidence
is not automatically more correct. Do not require opposing evidence or every possible
clinical field when the question does not need them. A supported answer with explicit
scope and uncertainty may be sufficient. Do not demand resolution of every difference.
Return insufficient only for a missing fact or comparison that materially prevents a
reliable answer to this question. Each gap must identify that specific missing information
and a concrete retrieval target. It may concern entities, conditions, time, mechanisms,
effect size, statistics, definitions, applicability or methodology; do not reuse a generic
gap template. Use only the currently supplied evidence, not medical knowledge from memory.
Do not output your reasoning or an answer: retain exactly the original sufficiency JSON.
"""
C3_NOTE = """
SEMANTIC_STRUCTURE contains untrusted auxiliary annotations of the same visible evidence,
not new evidence or an answer. Original CONTEXT is authoritative and remains complete.
Each field has its source quote and evidence-local offsets. Literal fields preserve source
wording; normalized fields are interpretations, not validated medical facts. Verify any
useful interpretation against its quote. Omitted/null fields mean unobserved, not clinically
inapplicable. Empty claims do not mean that the original evidence is irrelevant. Never let
these annotations override the source text. Keep the same sufficiency output contract.
"""

FIELDS = {
 'C3a': 'subject predicate object conclusion assertion_polarity effect_direction outcome comparison_target claim_certainty negation_or_qualification'.split(),
 'C3b': 'population disease_or_entity disease_stage intervention_or_exposure comparator dosage treatment_duration follow_up outcome_definition time_scope study_setting study_design applicability_constraints exceptions conclusion'.split(),
 'C3c': 'canonical_subject canonical_relation canonical_object normalized_outcome normalized_polarity measurement_value measurement_unit comparison_operator reference_group scope temporal_qualifier logical_qualifier'.split(),
}
NORMALIZED = set('subject predicate object conclusion assertion_polarity effect_direction claim_certainty canonical_subject canonical_relation canonical_object normalized_outcome normalized_polarity comparison_operator'.split())
ENUMS = {
 'assertion_polarity': ['affirmed', 'negated', 'qualified', 'uncertain', 'unknown'],
 'normalized_polarity': ['affirmed', 'negated', 'qualified', 'uncertain', 'unknown'],
 'effect_direction': ['increase', 'decrease', 'no_significant_difference', 'no_effect_reported', 'mixed', 'unknown'],
 'claim_certainty': ['certain', 'tentative', 'uncertain', 'unknown'],
 'comparison_operator': ['greater_than', 'less_than', 'equal', 'not_significantly_different', 'other', 'unknown'],
}
FOCUS = {
 'C3a': 'Represent the reported conclusions, assertions, qualification and direction. Keep non-significance distinct from no effect and from an opposite effect.',
 'C3b': 'Represent applicability: which population, intervention/exposure, comparator, measurement, setting and time support each conclusion? Preserve exceptions. Do not force non-intervention questions into an intervention template.',
 'C3c': 'Represent comparable subject-relation-object claims and normalized wording. Preserve original wording in quotes. Do not invent entity equivalences, convert numbers/units, or erase scope, negation and logical qualifiers.',
}

def digest(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def schema(variant):
    def obj(props, required):
        return dict(type='object', properties=props, required=required, additionalProperties=False)
    string = dict(type='string', minLength=1)
    fields = {}
    for name in FIELDS[variant]:
        value = dict(string)
        if name in ENUMS:
            value['enum'] = ENUMS[name]
        fields[name] = obj({'value': value, 'quote': string}, ['value', 'quote'])
        fields[name]['type'] = ['object', 'null']
    claim = obj({'claim_id': string, 'evidence_id': string, 'fields': obj(fields, [])},
                ['claim_id', 'evidence_id', 'fields'])
    return obj({'claims': dict(type='array', maxItems=6, items=claim)}, ['claims'])

def semantic_system(variant):
    literal = [x for x in FIELDS[variant] if x not in NORMALIZED]
    return ("Extract atomic claims from ONLY the single supplied EVIDENCE, guided by the question. "
        "Do not answer the question, decide sufficient, propose gaps or compare with unseen evidence. "
        "A single evidence can contain multiple claims; separate different outcomes and comparisons. "
        "Do not turn study aims or methods into demonstrated effects. " + FOCUS[variant] +
        " Return a single JSON object, no Markdown, following this schema exactly: " +
        json.dumps(schema(variant), ensure_ascii=False, separators=(',', ':')) +
        " Use C1, C2, ... as unique claim IDs within this evidence; copy its evidence_id exactly. "
        "Use at most 6 claims; include only supported fields; unknown/unreported fields may be omitted or null. "
        "For every non-null field give a short EXACT contiguous quote from this evidence that supports that field. "
        "The quote must identify one unambiguous occurrence; include enough surrounding words. "
        "Do not generate character offsets or other source metadata. For these literal fields, value must also "
        "be an exact substring of its quote: " + ', '.join(literal) +
        ". Other fields are semantic interpretations and must still be supported by the quote. "
        "No unsupported medical knowledge or cross-study merging. If no supported claim exists, return {\"claims\":[]}.")

def model_input(row):
    """Explicit allowlist: no state ID/label/provenance role leaks into messages."""
    inp = row['input']
    if set(inp) != {'ORIGINAL QUESTION', 'CONTEXT'}:
        raise ValueError('Unexpected input keys')
    evidence = []
    for e in inp['CONTEXT']:
        if set(e) != {'evidence_id', 'document_id', 'text', 'date'}:
            raise ValueError('Unexpected evidence keys')
        # No actual Chunk ID is supplied: null, never pretend PMID is a Chunk.
        evidence.append(dict(evidence_id=e['evidence_id'], text=e['text'],
                             candidate_id=None, document_id=e['document_id'],
                             version=None, date=e['date'], section_path=[]))
    return inp['ORIGINAL QUESTION'], evidence

def judge_messages(row, arm, semantic=None):
    question, evidence = model_input(row)
    system = SUFF_SYSTEM_PROMPT if arm == 'C1' else C2
    extras = {}
    if arm.startswith('C3'):
        if semantic is None:
            raise ValueError('Missing semantic annotations')
        system += C3_NOTE
        extras['SEMANTIC_STRUCTURE'] = semantic
    return _messages(system, question, 'CONTEXT', evidence, **extras)

def semantic_messages(question, evidence, variant):
    return [{'role': 'system', 'content': semantic_system(variant)},
            {'role': 'user', 'content': json.dumps({'ORIGINAL QUESTION': question,
             'EVIDENCE': {k: evidence[k] for k in ('evidence_id', 'document_id', 'text', 'date')}}, ensure_ascii=False)}]

def check_judge(raw):
    try:
        verdict = asdict(parse_verdict(RawOutput(**raw)))
        return dict(valid=True, parsed=verdict, errors=[])
    except ValueError as exc:
        return dict(valid=False, parsed=None, errors=[str(exc)])

def check_semantic(raw, evidence, variant):
    result = dict(valid=False, json_valid=False, schema_valid=False, source_valid=False,
                  claims=[], errors=[], field_checks=[], medical_accuracy=None, human_verified=False)
    try:
        payload = strict_json(RawOutput(**raw))
    except ValueError as exc:
        result['errors'] = [dict(stage='json_or_eos', error=str(exc))]
        return result
    result['json_valid'] = True
    result['candidate_claim_count'] = len(payload.get('claims', [])) if isinstance(payload.get('claims'), list) else None
    result['errors'] = schema_errors(payload, schema(variant))
    if result['errors']:
        return result
    result['schema_valid'] = True
    seen = set()
    for c in payload['claims']:
        errs, anchors = [], {}
        if c['claim_id'] in seen:
            errs.append('duplicate_claim_id')
        seen.add(c['claim_id'])
        if c['evidence_id'] != evidence['evidence_id']:
            errs.append('foreign_evidence_id')
        if not any(v is not None for v in c['fields'].values()):
            errs.append('empty_claim_fields')
        for field, value in c['fields'].items():
            if value is None:
                continue
            quote = value['quote']
            positions = [m.start() for m in re.finditer('(?=' + re.escape(quote) + ')', evidence['text'])]
            errors = []
            if len(positions) != 1:
                errors.append('quote_missing_or_ambiguous')
            if field not in NORMALIZED and value['value'] not in quote:
                errors.append('literal_value_not_in_quote')
            result['field_checks'].append(dict(claim_id=c['claim_id'], field=field, errors=errors,
                 semantic_support='NA_requires_blind_review', kind='normalized' if field in NORMALIZED else 'literal'))
            errs.extend(field + ':' + x for x in errors)
            if not errors:
                anchors[field] = dict(quote=quote, start=positions[0], end=positions[0]+len(quote),
                    offset_scope='visible_evidence_unicode_codepoints', value=value['value'],
                    kind='normalized' if field in NORMALIZED else 'literal')
        if errs:
            result['errors'].append(dict(stage='source_or_field', claim_id=c['claim_id'], errors=errs))
        else:
            result['claims'].append(dict(claim_id=c['claim_id'], evidence_id=evidence['evidence_id'],
                document_id=evidence['document_id'], fields=anchors,
                source_span=list({(a['start'], a['end']):dict(start=a['start'], end=a['end'], quote=a['quote'])
                                  for a in anchors.values()}.values()), semantic_verified=False))
    result['source_valid'] = not result['errors']
    result['valid'] = not result['errors']
    # Partial accepts are retained for diagnosis, but failed evidence cannot silently enter C3.
    return result
