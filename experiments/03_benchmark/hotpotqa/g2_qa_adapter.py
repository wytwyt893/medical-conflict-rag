"""G2 HotpotQA adapter. Gold labels never enter model calls."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "experiments/03_benchmark/common"),
    str(ROOT / "experiments/03_benchmark/tempomed"),
]

from medical_conflict_rag.contracts import IdentityError
from medical_conflict_rag.model_ports import QwenRoles, SetRSelector
from s2g_partner_service import Session, S2gRetriever, CandidateCatalog
from prepare_s2g_partner import DiskCatalog
from source_context import SourceContextBackend
from online_retriever import OnlinePartnerPorts
from run_gap_selection import ExtractorGapPorts, ADAPTER

OLD_RUN = ROOT / (
    "artifacts/runs/03_benchmark/hotpotqa/"
    "partner_full_import_20261124_01"
)


def verify_existing_index(bound, manifest):
    """Validate old import receipts without reusing its closed approval."""
    old = json.loads((OLD_RUN / "manifest.json").read_text())
    status = json.loads((OLD_RUN / "status.json").read_text())
    done = json.loads((OLD_RUN / "completion.json").read_text())

    if old["binding"] != bound:
        raise IdentityError("Collection/bundle binding changed")
    if status["state"] != "completed":
        raise IdentityError("Original import is incomplete")
    if done["status"] != "full_import_and_retrieval_passed":
        raise IdentityError("Original retrieval check did not pass")
    if done["chunk_count"] != manifest["chunk_count"]:
        raise IdentityError("Original chunk count mismatch")

    # Reuse the existing receipt validator, read-only.
    audit = object.__new__(Session)
    audit.manifest = manifest
    audit.bound = bound
    audit.events = OLD_RUN / "session/events.jsonl"

    if not audit.events.is_file():
        raise IdentityError("Original import receipts are missing")

    completed = audit.completed()
    if len(completed) != len(manifest["shards"]):
        raise IdentityError("Not all imported shards have valid receipts")

    return len(completed)


class ExistingIndexSession(Session):
    """Fresh authorized retrieval ledger + verified prior import."""
    def require_complete(self, *, live=False):
        if live and self.mode != "live":
            raise ValueError("Live retrieval requires live session")
        verify_existing_index(self.bound, self.manifest)


class WikiSourceCatalog:
    """Replace medical PMID metadata with actual Wikipedia titles."""
    def __init__(self, candidates):
        self.candidates = candidates

    def metadata(self, document_id):
        candidate = self.candidates[document_id]
        if candidate.source.document_id != document_id:
            raise IdentityError("Wikipedia document identity mismatch")
        title = (candidate.source.section_path[0]
                 if candidate.source.section_path else None)
        return {
            "document_id": document_id,
            "title": title,
            "publication_year_as_released": None,
            "confirmed_guideline_version": None,
            "effective_date": None,
            "version_relationship": None,
        }


def assemble_g2_qa(retriever, setr_backend, qwen_backend,
                   budgets, catalog):
    """Reuse actual G2 Gap/Extractor/Judge loop; open QA reasoner."""
    roles = QwenRoles(
        qwen_backend,
        {key: budgets[key]
         for key in ("extractor", "judge", "reasoner")},
        citation_id_mode="call_local",
        document_order_mode="per_turn",
    )
    roles.backend = SourceContextBackend(
        qwen_backend, catalog, WikiSourceCatalog(catalog)
    )
    base = OnlinePartnerPorts(
        retriever,
        SetRSelector(setr_backend, budgets["setr"]),
        roles,
    )
    ports = ExtractorGapPorts(base)
    ports.extractor_mode = "joint"
    return ports, ADAPTER.run_gap_pipeline


if __name__ == "__main__":
    old = json.loads((OLD_RUN / "manifest.json").read_text())
    bound = old["binding"]
    bundle = Path(bound["bundle"])
    manifest = json.loads((bundle / "manifest.json").read_text())

    n = verify_existing_index(bound, manifest)
    print("旧索引导入凭据有效:", n, "个分片")

    disk = DiskCatalog(bundle)
    try:
        key = next(iter(disk))
        candidate = CandidateCatalog(disk)[key]
        info = WikiSourceCatalog(
            CandidateCatalog(disk)
        ).metadata(candidate.source.document_id)
        assert info["document_id"] == candidate.source.document_id
        print("Wikipedia原文映射正常:", info["title"])
    finally:
        disk.close()

    print("G2开放式QA适配模块：CPU自检通过")
    print("GPU调用：0，API调用：0")
