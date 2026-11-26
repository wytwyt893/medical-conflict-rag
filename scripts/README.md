# Scripts 目录

## 根目录

保留稳定的基础设施工具和仍存在跨文件依赖的脚本。

## extractor/

Extractor A/B/C 实验、数据预检、结果分析与评估工具。

## judge/

Judge Replay、Judge 状态与证据检查工具。

## archive/extractor_debug/

Extractor 阶段的单题实验、故障定位与探索性脚本。

## archive/legacy_versions/

历史版本。保留以供实验溯源，不作为默认入口。

## archive/backups/

原始备份文件。

## 注意事项

- 所有移动均记录在 migration_manifest.json。
- 完整原始目录已另行备份。
- 迁移后应从项目根目录执行脚本。
- 脚本移动不代表运行时兼容性已验证。
- 部分旧实验命令可能需要调整脚本路径。
- 正式运行 GPU 实验前需再次执行对应 preflight。
