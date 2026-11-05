#!/usr/bin/env python3
"""Read-only-source SetR data import. Standard library only; no GPU, network or upload."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / "data"
FORMAT = "setr_data_import_v1"
R1 = "outputs/setr_training/sft/setr_sft_final"
R2 = "data/medical_public/combined_v1/e1_medical_replay_70_30"
R3 = "data/medical_public/round3_zh/sft_v2"
DATASETS = {
    "rankzephyr": ("英文通用SetR训练记录，无独立完整检索库", None),
    "cpgqa": ("英文临床指南问答", 190),
    "bioasq14b": ("英文生物医学问答，PubMed标题+摘要", 67784),
    "cmedqa2": ("中文问诊，多位医生回答", 196673),
    "webmedqa": ("中文问诊回答", 191046),
    "cmedteb": ("中文医学检索问题与相关正文", 228674),
    "beir_nfcorpus": ("英文医学/营养检索，历史外评", 3633),
    "beir_scifact": ("英文科学断言证据检索，历史外评", 5183),
    "beir_trec_covid": ("英文新冠文献检索，历史外评", 171332),
    "client_eval": ("中科大脑甲方医学数据，仅本地使用", 40736),
}

def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()

def fingerprint(path, rows=False):
    digest, size, count, last = hashlib.sha256(), 0, 0, b""
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            digest.update(block); size += len(block); count += block.count(b"\n"); last = block[-1:]
    result = {"sha256": digest.hexdigest(), "bytes": size}
    if rows:
        result["records"] = count + int(size > 0 and last != b"\n")
    return result

def target(relative):
    path = DEST / relative
    if path.is_symlink() or not path.resolve().is_relative_to(DEST.resolve()):
        raise ValueError("Unsafe destination: " + relative)
    return path

def plan(source):
    items = []
    def add(src, dst, role, count=None):
        path = source / src
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(source):
            raise ValueError("Missing or unsafe source: " + str(path))
        items.append({"source": src, "path": dst, "role": role, "expected_records": count,
                      "jsonl": dst.endswith(".jsonl"), "bytes": path.stat().st_size})
    add(R1+"/setr_qwen_teacher_final.train", "rankzephyr/sft/round1/train.jsonl", "sft_train", 35327)
    add(R1+"/setr_qwen_teacher_final.eval", "rankzephyr/sft/round1/validation.jsonl", "historical_leaky_validation", 3926)
    for rnd, base, count, val in [(2,R2,9170,328),(3,R3,19248,1385)]:
        prefix = f"training_rounds/round{rnd}/"
        add(base+"/train.jsonl", prefix+"train.jsonl", "sft_train", count)
        add(base+"/validation.medical.jsonl", prefix+"validation.medical.jsonl", "medical_validation", val)
        add(base+"/manifest.json", prefix+"source_manifest.json", "historical_metadata")
    for name in ["record_provenance.jsonl","split_assignments.jsonl","data_quality_report.json"]:
        add(R2+"/"+name, "training_rounds/round2/"+name, "historical_audit")
    for name in ["record_lengths.jsonl","final_audit_v1/final_audit.json"]:
        add(R3+"/"+name, "training_rounds/round3/"+name, "historical_audit")
    add("outputs/medical_setr/checkpoints/round3_zh_e1_parent_ep1_v1/completed.json",
        "training_rounds/round3/training_completed.json", "completion_metadata")
    base="data/medical_public/cpgqa/processed_v2"
    for name,count in [("corpus.jsonl",190),("queries.jsonl",1097),("eval_labels.jsonl",1097),
                       ("duplicate_question_groups.jsonl",None),("manifest.json",None)]:
        add(base+"/"+name, "cpgqa/rag/"+name, "retrieval_input" if name in ["corpus.jsonl","queries.jsonl"] else "labels_or_audit_only", count)
    base="data/medical_public/bioasq/retrieval_ready_v1"
    add("data/medical_public/bioasq/pubmed_corpus_v1/corpus.jsonl", "bioasq14b/rag/corpus.jsonl", "retrieval_input",67784)
    for split,count in [("train",5728),("eval",279)]:
        for stem in ["queries","retrieval_gold","qa_labels"]:
            name=f"{stem}_{split}.jsonl"
            add(base+"/"+name, "bioasq14b/rag/"+name, "retrieval_input" if stem=="queries" else "evaluation_labels_only", count)
    for name in ["manifest.json","schema_version.json","validation_summary.json","excluded_queries.jsonl"]:
        add(base+"/"+name, "bioasq14b/rag/"+name,"historical_metadata")
    for name in ["audit_report.json","validation_summary.json"]:
        add("data/medical_public/bioasq/pubmed_corpus_v1/"+name,"bioasq14b/audit/corpus_"+name,"historical_audit")
    for dataset,counts in [("cmedqa2",(12000,1000)),("webmedqa",(8000,1000)),("cmedteb",(15000,955))]:
        base=f"data/medical_public/round3_zh/{dataset}/prepared_v3"
        add(base+"/corpus.jsonl",dataset+"/rag/corpus.jsonl","retrieval_input",DATASETS[dataset][1])
        for split,count in zip(["train","eval"],counts):
            for stem in ["queries","eval_labels"]:
                name=f"{stem}_{split}.jsonl"
                add(base+"/"+name,dataset+"/rag/"+name,"retrieval_input" if stem=="queries" else "evaluation_labels_only",count)
        for name in ["report.json","audit.jsonl"]:
            add(base+"/"+name,dataset+"/audit/"+name,"historical_metadata")
    for dataset,count in [("nfcorpus",323),("scifact",300),("trec-covid",50)]:
        local="beir_"+dataset.replace("-","_")
        base=f"data/beir/{dataset}/processed"
        for name,expected in [("corpus.jsonl",DATASETS[local][1]),("queries_test.jsonl",count),("qrels_test.jsonl",None),("manifest.json",None)]:
            add(base+"/"+name,local+"/rag/"+name,"retrieval_input" if name in ["corpus.jsonl","queries_test.jsonl"] else "labels_or_audit_only",expected)
    add("client_eval/chunks_v1_noref_dedup_full.jsonl","client_eval/rag/corpus.jsonl","original_embedding_text_preserved",40736)
    for name in ["queries_screened.jsonl","queries_full.jsonl","eval_labels.jsonl","identical_text_groups.jsonl",
                 "evaluation_protocol.json","audit_summary.json","manifest.json"]:
        add("client_eval/prepared_v1/"+name,"client_eval/rag/"+name,
            "retrieval_input" if name.startswith("queries_") else "labels_or_audit_only",
            {"queries_screened.jsonl":1255,"queries_full.jsonl":1263,"eval_labels.jsonl":1263}.get(name))
    return items

def install(temp, dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if dest.is_symlink() or not dest.is_file() or fingerprint(dest)!=fingerprint(temp):
            raise ValueError("Refusing to overwrite different file: "+str(dest))
        return
    os.replace(temp,dest)

def generated(work,relative,content):
    temp=work/("meta-"+hashlib.sha256(relative.encode()).hexdigest())
    temp.write_bytes(content)
    path=target(relative);install(temp,path)
    return {"path":relative,"role":"generated_metadata",**fingerprint(path)}

def copy(source,work,item):
    src=source/item["source"];before=src.stat()
    temp=work/("copy-"+hashlib.sha256(item["path"].encode()).hexdigest())
    with src.open("rb") as reader,temp.open("xb") as writer:
        shutil.copyfileobj(reader,writer,4*1024*1024)
    after=src.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError("Source changed during copy: "+str(src))
    original=fingerprint(src,item["jsonl"]);replica=fingerprint(temp,item["jsonl"])
    if original!=replica:raise ValueError("Copy checksum mismatch: "+item["path"])
    if item["expected_records"] is not None and replica.get("records")!=item["expected_records"]:
        raise ValueError("Unexpected record count: "+item["path"]+" "+str(replica))
    install(temp,target(item["path"]))
    return {"path":item["path"],"source":item["source"],"role":item["role"],"method":"byte_identical_copy",**replica}

def question(row):
    messages=row["messages"]
    if [m["role"] for m in messages]!=["system","user","assistant"]:
        raise ValueError("Unexpected SFT roles: "+str(row.get("id")))
    prefix=messages[1]["content"].split("\n\n",1)[0]
    match=re.search(r"Select the passages based on their relevance to the search query: (.*)\.\Z",prefix,re.S)
    if not match:raise ValueError("Unexpected SFT template: "+str(row.get("id")))
    normalized=" ".join(unicodedata.normalize("NFKC",match[1]).split()).casefold()
    return hashlib.sha256(normalized.encode()).hexdigest()

def inspect(path):
    ids,questions=set(),set()
    with path.open("rb") as stream:
        for line in stream:
            row=json.loads(line)
            if row["id"] in ids:raise ValueError("Duplicate SFT ID: "+row["id"])
            ids.add(row["id"]);questions.add(question(row))
    return {"records":len(ids),"unique_questions":len(questions)},ids,questions

def derive(work,rnd,parent,split,general_ids,provenance):
    outputs,counts,ids,questions={},Counter(),set(),set()
    with ExitStack() as stack,parent.open("rb") as stream:
        for raw in stream:
            row=json.loads(raw);identity=row["id"]
            if identity in ids:raise ValueError("Duplicate SFT ID: "+identity)
            ids.add(identity);questions.add(question(row))
            dataset=next((d for d in ["cpgqa","bioasq14b","cmedqa2","webmedqa","cmedteb"] if identity.startswith(d+":q:")),"rankzephyr")
            if dataset=="rankzephyr" and identity not in general_ids:raise ValueError("Unknown replay ID: "+identity)
            if rnd==2 and provenance.get(identity)!=("general_replay" if dataset=="rankzephyr" else dataset):
                raise ValueError("Round2 provenance mismatch: "+identity)
            relative=f"{dataset}/sft/round{rnd}/"+("replay.jsonl" if dataset=="rankzephyr" else split+".jsonl")
            if relative not in outputs:
                temp=work/("derived-"+hashlib.sha256(relative.encode()).hexdigest())
                outputs[relative]=(temp,stack.enter_context(temp.open("xb")))
            outputs[relative][1].write(raw);counts[dataset]+=1
    entries=[]
    for relative,(temp,_) in sorted(outputs.items()):
        dest=target(relative);install(temp,dest)
        entries.append({"path":relative,"role":"sft_"+split,"method":"stable_subsequence_original_record_bytes",
                        "derived_from":parent.relative_to(DEST).as_posix(),**fingerprint(dest,True)})
    return entries,dict(counts),ids,questions

def readme():
    lines=["# SetR历史数据本地副本","","原工程保留不变。本目录用于开发、历史训练复核和回归评测，不是新的独立盲测。",
           "逐文件来源、校验值、统计与历史划分审计见 manifest.json；数据标签未清洗、未重标、未重新划分。","",
           "| 数据集 | 检索语料条数 | 实际SFT训练 / 验证 | 说明 |","|---|---:|---|---|"]
    sft={"rankzephyr":"一轮35327/3926；二轮回放2951；三轮回放2184","cpgqa":"二轮1040/55","bioasq14b":"二轮5179/273",
         "cmedqa2":"三轮3866/352","webmedqa":"三轮2640/349","cmedteb":"三轮10558/684"}
    for name,(description,corpus) in DATASETS.items():
        lines.append(f"| {name} | {corpus if corpus is not None else '无独立完整库'} | {sft.get(name,'历史评测，未用于本轮SFT')} | {description} |")
    lines += ["","## 目录与用途","",
        "- 每个数据集独立目录：rag/保存语料、问题和官方标签，sft/roundN/保存对应正式训练/验证记录；dataset.json列本地文件。",
        "- training_rounds/round2/、round3/保留实际混合训练顺序和医学验证。round1/manifest.json引用rankzephyr原文件，避免重复复制。",
        "- 二轮Epoch2使用同一份二轮数据，不另存重复包。模型权重和训练状态不在本目录。",
        "- SFT中的assistant是Teacher示范；正确答案/证据读取rag/标签。标签不得输入embedding、检索或推理模型。",
        "- 源metadata/manifest保留原路径和当时状态；新manifest和dataset.json登记本地路径。三轮source_manifest.training_started=false是历史字段，training_completed.json记录实际完成。",
        "","## 问题池与训练集不能混用","",
        "- 中文rag/的train/eval为预处理问题池35000/2955，实际进入SFT的医学问题为17064/1385。",
        "- cpgQA整理问题池1097题，实际SFT1095题，划分1040/55。",
        "- BioASQ rag train/eval为5728/279；实际SFT5452题另分5179/273，官方279题和内部验证273题不同。",
        "- 一轮旧验证存在同题重叠，原样保留并标记，不能据此证明独立泛化。二/三轮不重新随机划分。",
        "- 旧训练问题与反复使用的验证/外评数据不能当作新系统未见的最终测试，ConflictMedQA和独立知识库另行准备。",
        "","## 特殊约束","",
        "- client_eval语料保留甲方原始embedding_text，未以content替换、未截断。筛选问题1255、原问题1263、标签1263；评测按筛选qid取标签。",
        "- client_eval仅限本地，未授权上传或分发。整份data/已被Git忽略，本次没有上传GitHub/HF。",
        "- cMedQA2/webMedQA为问诊回答，不代表事实认证的指南或天然知识冲突集。",
        "- 未复制模型、embedding、索引、Top20缓存、smoke、原始下载压缩包、隔离的不合格SFT、备用数据或已删除MuSiQue内容。",
        "- 本次是字节一致复制、原记录按来源拆分和轻量审计，未重做医学事实认证或穷尽语义/翻译重复检查。",
        "","## 复核","",chr(96)*3+"bash","python3 experiments/01_baseline/02_data_and_cpu_interfaces/import_setr_data.py --verify",chr(96)*3,""]
    return "\n".join(lines).encode()

def apply(source):
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/".import.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        items=plan(source)
        if shutil.disk_usage(DEST).free < sum(i["bytes"] for i in items)*2+1024**3:
            raise ValueError("Insufficient disk space")
        with tempfile.TemporaryDirectory(prefix=".import-",dir=DEST) as tempdir:
            work=Path(tempdir);entries=[]
            for i,item in enumerate(items,1):
                entries.append(copy(source,work,item))
                if i==1 or i%10==0 or i==len(items):print(f"[copy] {i}/{len(items)} {item['path']}",flush=True)
            train_stats,general_ids,train_q=inspect(target("rankzephyr/sft/round1/train.jsonl"))
            val_stats,_,val_q=inspect(target("rankzephyr/sft/round1/validation.jsonl"))
            split_audit={"round1":{"train":train_stats,"validation":val_stats,"question_overlap":len(train_q&val_q),
                                   "known_historical_overlap_preserved":True}}
            provenance={}
            with target("training_rounds/round2/record_provenance.jsonl").open() as stream:
                for line in stream:
                    row=json.loads(line);provenance[row["id"]]=row["source_dataset"]
            expected={(2,"train"):{"bioasq14b":5179,"cpgqa":1040,"rankzephyr":2951},
                      (2,"validation"):{"bioasq14b":273,"cpgqa":55},
                      (3,"train"):{"cmedqa2":3866,"cmedteb":10558,"webmedqa":2640,"rankzephyr":2184},
                      (3,"validation"):{"cmedqa2":352,"cmedteb":684,"webmedqa":349}}
            sft_counts={}
            for rnd in [2,3]:
                ids,qsets={},{}
                for split,filename in [("train","train.jsonl"),("validation","validation.medical.jsonl")]:
                    derived,counts,ids[split],qsets[split]=derive(work,rnd,target(f"training_rounds/round{rnd}/{filename}"),split,general_ids,provenance)
                    if counts!=expected[(rnd,split)]:raise ValueError(f"Unexpected SFT counts {rnd}/{split}: {counts}")
                    entries+=derived;sft_counts[f"round{rnd}_{split}"]=counts
                overlap=len(qsets["train"]&qsets["validation"])
                if overlap or ids["train"]&ids["validation"]:raise ValueError(f"Unexpected round{rnd} split overlap; no labels or splits changed")
                split_audit[f"round{rnd}"]={"question_overlap":overlap,"record_id_overlap":0,
                    "train_unique_questions":len(qsets["train"]),"validation_unique_questions":len(qsets["validation"])}
                print(f"[split_audit] round{rnd} question_overlap={overlap}",flush=True)
            corpus_counts={}
            for name,(description,corpus) in DATASETS.items():
                subset=[e for e in entries if e["path"].startswith(name+"/")]
                corpus_counts[name]=corpus
                descriptor={"dataset":name,"description":description,"corpus_records":corpus,
                    "files":[e["path"][len(name)+1:] for e in subset],
                    "use":"local_development_or_historical_regression_not_unseen_test",
                    "redistribution":"not_authorized" if name=="client_eval" else "not_reviewed_no_upload"}
                entries.append(generated(work,name+"/dataset.json",encode(descriptor)))
            for rnd in [1,2,3]:
                paths=["rankzephyr/sft/round1/train.jsonl","rankzephyr/sft/round1/validation.jsonl"] if rnd==1 else [
                    f"training_rounds/round{rnd}/train.jsonl",f"training_rounds/round{rnd}/validation.medical.jsonl"]
                descriptor={"round":rnd,"data_files_relative_to_data_root":paths,"split_audit":split_audit[f"round{rnd}"],
                    "actual_epochs_using_this_package":5 if rnd==1 else 2 if rnd==2 else 1,
                    "note":"Round2 epoch1/extra epoch reuse identical data; round3 starts from round2 epoch1"}
                entries.append(generated(work,f"training_rounds/round{rnd}/manifest.json",encode(descriptor)))
            entries.append(generated(work,"README.md",readme()))
            manifest={"format":FORMAT,"source_project":str(source),"raw_inputs_modified":False,"gpu_used":False,"uploaded":False,
                "official_labels_modified":False,"historical_splits_preserved":True,"split_audit":split_audit,
                "sft_counts":sft_counts,"corpus_counts":corpus_counts,"files":sorted(entries,key=lambda e:e["path"]),
                "total_data_bytes":sum(e["bytes"] for e in entries),"file_count":len(entries),
                "limitations":["Not an unseen final benchmark","Historical round1 question leakage retained",
                "No new semantic or translated-question audit","Source metadata paths and historical flags preserved",
                "No conflict benchmark added"]}
            generated(work,"manifest.json",encode(manifest))
            print(json.dumps({"status":"COMPLETE","files":len(entries),"bytes":manifest["total_data_bytes"],
                "split_audit":split_audit,"sft_counts":sft_counts},ensure_ascii=False),flush=True)

def verify(source):
    manifest=json.loads(target("manifest.json").read_text())
    if manifest["format"]!=FORMAT or manifest["source_project"]!=str(source):raise ValueError("Unexpected manifest")
    for entry in manifest["files"]:
        expected={k:entry[k] for k in ["sha256","bytes","records"] if k in entry}
        if fingerprint(target(entry["path"]),"records" in entry)!=expected:raise ValueError("Destination changed: "+entry["path"])
        if entry.get("method")=="byte_identical_copy" and fingerprint(source/entry["source"],"records" in entry)!=expected:
            raise ValueError("Source changed since import: "+entry["source"])
    print(json.dumps({"status":"VERIFIED","files":manifest["file_count"],"bytes":manifest["total_data_bytes"],
        "source_and_copies_equal":True,"historical_splits_preserved":True,"gpu_used":False},ensure_ascii=False))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root",type=Path,default=Path("/data/setr_repro"))
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run",action="store_true");mode.add_argument("--apply",action="store_true");mode.add_argument("--verify",action="store_true")
    args=parser.parse_args();source=args.source_root.resolve()
    if source==ROOT or source.is_relative_to(DEST.resolve()):raise ValueError("Source must be outside destination")
    if args.dry_run:
        items=plan(source)
        print(json.dumps({"source_files":len(items),"copy_bytes":sum(i["bytes"] for i in items),
            "derived_sft_bytes_estimate":sum((source/p).stat().st_size for p in [R2+"/train.jsonl",R2+"/validation.medical.jsonl",R3+"/train.jsonl",R3+"/validation.medical.jsonl"]),
            "datasets":list(DATASETS),"gpu_used":False},ensure_ascii=False,indent=2))
    elif args.apply:apply(source)
    else:verify(source)

if __name__=="__main__":
    main()
