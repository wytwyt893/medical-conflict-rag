from pathlib import Path
import json
import re
import tomllib
import shutil

ROOT = Path("/data/wyt/medical_conflict_rag")
RUNNER = ROOT / "experiments/03_benchmark/common/run_classification.py"
BACKUP = RUNNER.with_name("run_classification.py.pre_parallel_ab.bak")
SOURCE = ROOT / "experiments/03_benchmark/healthcontradict/full.toml"

original = RUNNER.read_text(encoding="utf-8")
assert "independent_full_ab_v1" not in original
assert not BACKUP.exists()

old_guard = """        if cfg.get('physical_gpus') != [0, 1] or cfg.get('length_profile', 'frozen_v2') != profile:
            raise ValueError('全量沿用已测双卡、各Benchmark原长度配置')"""

new_guard = """        independent_ab = (
            cfg.get('extractor_ab_protocol') == 'independent_full_ab_v1'
            and cfg.get('physical_gpus') is None
            and cfg['dataset'] == 'healthcontradict'
            and cfg['question_count'] == 81
            and cfg['reuse_index'] is True
            and cfg.get('extractor_mode') in {'joint', 'document_wise'}
            and cfg['physical_gpu'] == (
                0 if cfg.get('extractor_mode') == 'joint' else 1
            )
        )
        if ((cfg.get('physical_gpus') != [0, 1] and not independent_ab)
                or cfg.get('length_profile', 'frozen_v2') != profile):
            raise ValueError('全量双卡配置或显式独立A/B协议不匹配')"""

assert original.count(old_guard) == 1
updated = original.replace(old_guard, new_guard)

run_header = re.search(
    r'^def run\([^\n]*extractor_mode[^\n]*\):\n'
    r'    cfg, evaluation, frozen = load_config\(config\)\n',
    updated, re.M
)
assert run_header, "未找到已安装的 Extractor 模式 run()"

guard = """    if cfg.get('extractor_ab_protocol') == 'independent_full_ab_v1':
        if (shard is not None
                or extractor_mode != cfg.get('extractor_mode')):
            raise ValueError('独立A/B配置与Extractor模式或分片不匹配')
"""

updated = (
    updated[:run_header.end()] + guard
    + updated[run_header.end():]
)
compile(updated, str(RUNNER), "exec")

source = SOURCE.read_text(encoding="utf-8")
assert source.count("physical_gpus = [0, 1]") == 1

def replace_key(text, key, value):
    pattern = rf"(?m)^([ \t]*{re.escape(key)}[ \t]*=[ \t]*).*$"
    result, n = re.subn(
        pattern, lambda m: m.group(1) + value, text
    )
    assert n == 1, (key, n)
    return result

items = {}
for arm, (mode, gpu) in {
    "A": ("joint", 0),
    "B": ("document_wise", 1),
}.items():
    name = f"full_{mode}_parallel_20261126_02"
    config = f"experiments/03_benchmark/healthcontradict/{name}.toml"
    run = f"artifacts/runs/03_benchmark/healthcontradict/{name}"
    assert not (ROOT / config).exists()
    assert not (ROOT / run).exists()

    text = source.replace("physical_gpus = [0, 1]\n", "")
    text = replace_key(text, "physical_gpu", str(gpu))

    marker = "reuse_index = true\n"
    assert text.count(marker) == 1
    text = text.replace(
        marker,
        marker +
        'extractor_ab_protocol = "independent_full_ab_v1"\n' +
        f'extractor_mode = "{mode}"\n',
        1,
    )

    for key, value in (
        ("approved_run", json.dumps(run)),
        ("planned_run", json.dumps(run)),
        ("approved_config", json.dumps(config)),
        ("gpu_execution_approved", "false"),
        ("user_instruction", json.dumps(
            "待本次明确批准：HealthContradict完整81题；"
            f"物理GPU{gpu}，Extractor={mode}；"
            "固定原始模型/索引/Loop，不训练不自动重试。",
            ensure_ascii=False,
        )),
    ):
        text = replace_key(text, key, value)

    parsed = tomllib.loads(text)
    assert "physical_gpus" not in parsed
    assert parsed["runtime"]["gpu_execution_approved"] is False
    items[arm] = (config, run, text)

# 完成所有静态验证后才写入。
shutil.copy2(RUNNER, BACKUP)
RUNNER.write_text(updated, encoding="utf-8")

for config, run, text in items.values():
    with (ROOT / config).open("x", encoding="utf-8") as f:
        f.write(text)

print("===== 独立全量A/B配置准备完成 =====")
print("原运行器备份:", BACKUP)
for arm, (config, run, _) in items.items():
    print(arm, "配置:", config)
    print(arm, "结果:", run)
print("普通全量双卡规则仍保留")
print("两组审批均为 False")
