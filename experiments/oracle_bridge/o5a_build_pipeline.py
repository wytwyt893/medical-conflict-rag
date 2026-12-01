#!/usr/bin/env python3
"""Create isolated Oracle-enabled pipeline. CPU only."""
import ast
import difflib
import hashlib
from pathlib import Path

R = Path("/data/wyt/medical_conflict_rag")
SRC = R / "src/medical_conflict_rag/pipeline.py"
DST = R / "src/medical_conflict_rag/pipeline_oracle_bridge.py"

original = SRC.read_text(encoding="utf-8")
original_hash = hashlib.sha256(SRC.read_bytes()).hexdigest()

# Exact insertion point: after Extractor selection,
# before Evidence.from_sentence and EvidenceMemory.update.
anchor = (
    "                    extracted = tuple("
    "Evidence.from_sentence(item, state.history.get(item.candidate_id))\n"
    "                                      for item in picked)"
)

if original.count(anchor) != 1:
    raise SystemExit(
        "STOP: Extractor hook anchor not found exactly once"
    )

hook = '''                    # ORACLE BRIDGE HOOK BEGIN
                    # Only used by the isolated Oracle runner.
                    # Original Pipeline is never modified.
                    oracle_hook = getattr(
                        ports, "oracle_sentence_additions", None
                    )
                    if oracle_hook is not None:
                        additions = oracle_hook(
                            question_id, turn,
                            tuple(sentences), tuple(picked)
                        )
                        if not isinstance(additions, (tuple, list)):
                            raise IdentityError(
                                "Oracle hook must return a sequence"
                            )

                        registry = {
                            item.local_id: item for item in sentences
                        }
                        if len(registry) != len(sentences):
                            raise IdentityError(
                                "Duplicate canonical Sentence IDs"
                            )

                        already = {
                            item.local_id for item in picked
                        }
                        new_ids = set()

                        for item in additions:
                            if not isinstance(item, Sentence):
                                raise IdentityError(
                                    "Oracle must return canonical Sentences"
                                )
                            if (
                                item.local_id not in registry
                                or registry[item.local_id] != item
                            ):
                                raise IdentityError(
                                    "Oracle Sentence not in current input"
                                )
                            if (
                                item.local_id in already
                                or item.local_id in new_ids
                            ):
                                raise IdentityError(
                                    "Duplicate Oracle Sentence"
                                )
                            new_ids.add(item.local_id)

                        # Preserve original selections, then append
                        # additions in canonical Sentence-map order.
                        picked = tuple(picked) + tuple(
                            item for item in sentences
                            if item.local_id in new_ids
                        )
                    # ORACLE BRIDGE HOOK END
'''

modified = original.replace(anchor, hook + anchor)

# Static checks: only the intended insertion is allowed.
assert modified.replace(hook, "", 1) == original
ast.parse(modified)

if DST.exists():
    existing = DST.read_text(encoding="utf-8")
    if existing != modified:
        raise SystemExit(
            "STOP: existing Oracle pipeline differs; no overwrite"
        )
    print("Oracle pipeline already exists and matches.")
else:
    DST.write_text(modified, encoding="utf-8")
    print("Created independent Oracle pipeline.")

if hashlib.sha256(SRC.read_bytes()).hexdigest() != original_hash:
    raise SystemExit("STOP: original pipeline changed")

diff = list(difflib.unified_diff(
    original.splitlines(),
    modified.splitlines(),
    fromfile="original/pipeline.py",
    tofile="oracle/pipeline_oracle_bridge.py",
    lineterm=""
))

print("\n=== O5a BUILD RESULT ===")
print("ORIGINAL_SHA256 =", original_hash)
print("ORACLE_SHA256   =",
      hashlib.sha256(DST.read_bytes()).hexdigest())
print("ORIGINAL_UNCHANGED = True")
print("HOOK_COUNT =", modified.count(
    "# ORACLE BRIDGE HOOK BEGIN"
))
print("HOOK_INSIDE_EXTRACTOR = True")

print("\n=== PATCH DIFF ===")
for line in diff:
    print(line)

print("\nOUTPUT =", DST)
print("GPU_CALLS = 0")
print("API_CALLS = 0")
