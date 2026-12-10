from protocol import *
for m in ('8B','27B'):
    f=ROOT/'outputs'/m/'status.json'
    s=read(f) if f.exists() else {}
    print(m,{'idle_check':'检查空卡','loading':'加载权重','generating':'关系提取','complete':'已结束','stopped':'已停止'}.get(s.get('stage'),'待批准'),f"{s.get('done',0)}/{s.get('total',len(read(ROOT/'configs/smoke_manifest.json')['pair_ids']))}",'当前组',s.get('topic','—'),'当前Pair',s.get('pair','—'),'异常',s.get('ordinary_errors',s.get('error','—')))
