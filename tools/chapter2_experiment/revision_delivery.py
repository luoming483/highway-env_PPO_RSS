"""Write revision captions/README and deliver; never regenerate simulations."""
from pathlib import Path
import argparse,json,hashlib,shutil
import pandas as pd
import numpy as np
import plot_revision as plot
OUT=plot.OUT;DATA=OUT/'data';HERE=Path(__file__).resolve().parent
DEFAULT_DEST = OUT / "delivery"


def main(dest=DEFAULT_DEST):
    stat=json.loads((DATA/'figure_statistics_revision.json').read_text(encoding='utf-8'));c=stat['C1']
    history = OUT / 'archive_before_c1_revision/original_hashes.json'
    original = json.loads(history.read_text(encoding='utf-8')) if history.exists() else {}
    checked={k:hashlib.sha256((HERE.parents[1]/k).read_bytes()).hexdigest()==v for k,v in original.items()}
    assert all(checked.values()),[k for k,v in checked.items() if not v]
    (DATA/'unchanged_data_verification.json').write_text(json.dumps(dict(checked_files=len(checked),all_unchanged=True if history.exists() else None,files=checked),ensure_ascii=False,indent=2),encoding='utf-8')
    prefix='简化运动学数值实验；C1：自车初速20 m/s、目标车道初始后车25 m/s、初始后向净间距16 m、当前车道前车15 m/s'
    captions={
    7:f'图 2.7 C1换道过程的俯视轨迹与车辆轮廓快照（{prefix}）。保留绝对时间：4.5 s开始换道，7.5 s完成；阴影为记录到的横向过渡期6.0–7.5 s。原1.4–3.0 s为相对换道起点的参考区间，本次0.2 s采样首次记录重叠在起点后1.5 s。FV1仅在绘图中沿d方向偏移+0.12 m，轮廓快照间隔1 s。纵向与横向比例不一致，车辆轮廓为示意。',
    8:f'图 2.8 C1自车与初始目标车道后车的速度、加速度时序（{prefix}）。跨子图灰带表示实际换道过程4.5–7.5 s；RV1最小加速度为−1.937 m/s²，位于4.0 s；RV1在3.8 s采样时已行驶到自车前方，车辆编号保持不变。橙色速度点取最接近换道边界的原始采样时刻4.4 s和7.4 s，不增加插值样本。',
    9:f'图 2.9 C1的投影净间距与碰撞时间（{prefix}）。浅橙点线为EV–RV1尚未发生横向重叠时的纵向投影量，橙色虚线为横向重叠后的量；蓝色为EV–FV1。标注g_min仅在横向重叠区间统计，为5.075 m；同一车对该区间最小TTC为19.455 s。投影间距为负不代表不同车道车辆发生碰撞；不闭合时TTC留空。5 m与2 s虚线分别为基础间距和TTC阈值。',
    10:'图 2.10 全部场景与S4子集的安全性、舒适性和效率指标箱线图（简化运动学数值实验）。上排全部场景每方法120组，下排S4每方法30组；每个指标在各子集中均除以该子集M3的均值，参考线为1。箱体为Q1–Q3，箱内线为中位数，须为1.5倍四分位距内最远观测，空心点为离群观测，全部保留；↑表示越大越好，↓表示越小越好。|a_R|max为后车加速度绝对峰值，包含加速与制动，不再使用旧图的仅制动强度；两排分母分别计算。',
    11:'图 2.11 基准场景首次规划的候选方案总代价与安全裕度（简化运动学数值实验）。保持原base场景数据，不用C1替换本图；总代价除以该周期六个已计算候选的最小值。黑色五角星表示所评价可行候选中的最优方案，不表示连续策略空间的全局最优解。两车道道路右侧无可用车道，五条右换道记录无有效数值，未虚构散点。',
    12:'图 2.12 四类交互场景下M1的指标分布（简化运动学数值实验）。每类场景30组；箱体为Q1–Q3，黑线为中位数，白方块为均值，须为1.5倍四分位距内最远观测，空心圆为离群点。纹理密度已减半；(a)虚线为5 m间距阈值；(b) TTC阈值2 s未在图中显示。'}
    for n,text in captions.items():(OUT/'figs'/f'fig2_{n}_{plot.NAMES[n]}_caption.txt').write_text(text+'\n',encoding='utf-8')
    (OUT/'figs/CAPTIONS.zh-CN.md').write_text('# 可直接用于Word题注的文本\n\n'+'\n\n'.join(captions.values())+'\n',encoding='utf-8')
    summary=pd.read_csv(DATA/'metric_summary_revision.csv');batch=pd.read_csv(DATA/'metrics_display_revision.csv')
    lines=['# 第二章仿真结果图：C1与排版修订','',
    '**本组图均为简化运动学数值实验。** 本次只新增C1场景运行，未修改仿真、优化、后车响应、代价函数、约束、种子及执行逻辑；原363次实验的原始文件保持不变。图2.7–2.9使用C1，图2.10–2.12按各自原有场景绘制。更新日期：2026-11-23。','',
    '图形均为14.6 cm宽，基础字号9.5 pt、刻度和图例8.5 pt；PDF字体嵌入、SVG文字可编辑、PNG600 dpi。图题单独保存于 `CAPTIONS.zh-CN.md` 和每图 `_caption.txt`，用于Word题注，图内不堆叠长图题。',
    '', '## C1 场景参数与实测指标','',
    '|参数|值|','|---|---|','|自车初速|20 m/s|','|目标车道初始后车RV1初速|25 m/s|','|初始后向净间距|16 m|','|当前车道前车FV2速度|15 m/s|','|目标车道前车FV1速度|25 m/s，沿用原设置|','|自车/当前前车/目标前车初始中心位置|0 / 45 / 85 m|','|种子/方法|0 / M1|','|预测/采样/重规划周期|8 / 0.2 / 1 s|','|换道持续时间|3 s|','|期望速度|25 m/s|','',
    '|验收项|要求|实际值|结论|','|---|---|---:|---|',
    f'|RV1最小加速度|≤−2.0 m/s²|{c["rear_a_min"]:.6f} m/s²|未达到|',
    f'|EV–RV1最小TTC（横向重叠且闭合）|2–4 s|{c["ttc_RE_min_active"]:.6f} s|未达到指定区间|',
    f'|EV–RV1最小投影净间距（横向重叠）|6–12 m|{c["g_RE_min_active"]:.6f} m|未达到指定区间|','',
    '验收三项均未达到，没有更换种子、调整权重、延长搜索或修改后车模型凑数。后车减速度虽然四舍五入后接近−2.0，仍严格按原始数值判定未达到。TTC大于4 s不表示更危险，只表示没有产生指定的临界交互过程。',
    f'实际过程：首周期所有左换道候选均未通过复核，系统先保持车道。RV1在{c["rear_overtakes_first_sample"]:.1f} s采样时已超过自车；自车于{c["start"]:.1f} s开始换道、{c["end"]:.1f} s完成，首次记录车身横向投影重叠为{c["first_overlap_sample"]:.1f} s。因此实际是自车在RV1通过后并入其后方，不是初始后车仍在后方时急制动让行。',
    '保留绝对时间是用户确认的方案。阴影仅覆盖实际记录到的6.0–7.5 s；0.2 s采样与4.5 s起点不对齐，因此首次记录重叠相对起点是1.5 s，不能强行使用旧场景的1.4 s。换道边界纵向坐标按实际执行的恒加速度区间求值，仅用于事件标线，不改变轨迹采样。',
    '', '**指标口径不能混用：**',
    f'- `run_metrics_C1.csv` 的ttc_min={c["all_neighbors_ttc_min"]:.6f} s是所有相关周车中的最小值，并非EV–RV1，不能用它宣称C1的指定车对达到2–4 s。',
    f'- 不考虑横向占用、只看EV–RV1纵向投影时，最小TTC为{c["ttc_RE_min_projection_only"]:.6f} s，最小投影间距为{c["g_RE_projection_min_all"]:.6f} m。这些值发生在车辆分处两车道期间，不等价于真实追尾风险或碰撞。图2.9用浅色点线保留这些阶段，避免隐藏原始过程。',
    '- 图2.9的g_min标注及验收采用横向投影重叠后的同一车对；TTC使用该时刻实际前后顺序和正闭合速度，不将RV1永久当作后车。净间距按旋转车身的纵向投影计算。',
    f'- 观察到首次通过200m终点的时间为{c["road_observation_end"]:.6f} s，最后参与统计的样本为{c["last_sample"]:.1f} s。无采样碰撞不等于连续时间安全证明。','',
    '数据来源：`../data/trajectory_C1_0_M1.csv`、`candidates_C1.csv`、`run_metrics_C1.csv`；派生的车对指标在 `C1_safety_series.csv`，三项验收在 `figure_statistics_revision.json`。',
    '', '## 图 2.10 统计口径（为何 M1≈M2）','',
    '改用箱线图，避免把“中位数±四分位距”误当成对称误差范围。上排为S1–S4共120个配对场景，下排仅S4的30个配对场景。三种方法共享每组初始状态；C1不加入任何批量统计。箱体端点为Q1/Q3，中线为中位数，须与离群值定义见图题。',
    '每个指标在每个子集中使用M3均值作共同分母，因此M3箱体的中位数不必等于1；M3均值才等于1。全部与S4两排的分母分别计算，不能把两排箱高直接当作原始量比较。原始单位下的均值、中位数、Q1、Q3、IQR及分母全部保存于 `metric_summary_revision.csv`。',
    '旧图的b_R,max=max(0,−min(a_R))只衡量制动。此次按要求改为|a_R|max=max_t|a_R(t)|，同时从已有RV1加速度原始序列重新统计，包含正向加速度，未只是改标签。这个更改属于指标展示口径，不改变仿真。',
    'M1与M2共享候选轨迹、首次QP、参数和执行方式，差别是M1增加一次后车响应搜索及一次自车更新。当反馈没有使后车约束明显收紧或放松时，第二次优化的结果可以与第一次相近。原基准场景M1和M2就是这种情况。下表显示批量配对差异，S4对子集的影响更明显；不能据此断言每个相近样本的原因都已被定位，需要逐周期约束日志才能逐例归因。','',
    '|子集|指标|M1均值|M2均值|M1相对M2变化|差异≤1e−6的配对数|','|---|---|---:|---:|---:|---:|']
    for name,sub in [('全部',batch),('S4 子集',batch[batch.scenario=='S4'])]:
        for field in ['g_min','ttc_min','jerk_rms','travel_time']:
            pv=sub.pivot(index=['scenario','seed'],columns='method',values=field)
            a,b=pv.M1.mean(),pv.M2.mean()
            lines.append(f'|{name}|{field}|{a:.6f}|{b:.6f}|{(a/b-1)*100:+.3f}%|{int((abs(pv.M1-pv.M2)<=1e-6).sum())}/{len(pv)}|')
    lines+=['','总体结果支持“在当前设置下有一定改善”的描述，不支持“加入博弈反馈后所有指标显著提升”。原M1批量数据仍有9/120组最小间距低于5m，M2为10/120、M3为11/120，失败样本没有删除。','', '## 六张图的题注','']
    lines.extend([captions[n]+'\n' for n in range(7,13)])
    lines+=['## 配色、文件与复现','',
    '从所给第二章图2.1的实体填充区域提取配色：E/EV青绿#1B8A83，R/RV1橙#CC8B2C，F/FV1蓝#2672A7，C/FV2灰蓝#697987。图2.8与2.9同步使用相同映射。方向图例和方法图例有独立含义，均在图例中明确说明。',
    '图2.7的FV1绘图偏移+0.12m只施加于显示的轨迹和轮廓，不影响任何数据文件、安全计算或C1验收。图2.8的灰带由单个图坐标补丁跨越两子图及中间留白；零线是0.6pt黑色虚线；图2.9图例在坐标区外。图2.11的“最优方案”仅指该次已评价候选中的最优项。',
    '全套输出在figs；每图有PDF/SVG/600dpi PNG以及独立题注txt。当前复现入口：','',
    '```powershell','python plot/replot_all.py                 # 仅重画，不运行仿真','python plot/run_c1_scenario.py            # 只按原逻辑重跑C1','python plot/check_revision.py             # 检查宽度、字体、C1与数据完整性','```','',
    '原始实验设置和算法边界保留在 `EXPERIMENT_METHODS_BEFORE_REVISION.md`，该文件仅为旧版说明存档，其中旧图尺寸、配色和旧题注由本README替代。原始数据字典仍为 `data_dictionary.csv`；C1安全序列额外保存未掩码投影值、是否横向重叠、重叠期净间距与TTC，用空值表示不闭合/不适用。',
    f'数据完整性：已核对{len(checked)}个文件的SHA256，包含simulate.py、原始轨迹、原run_metrics与candidates及初次C1输出；全部未发生变化。证明保存在 `unchanged_data_verification.json`。',
    '本次没有修改论文Word正文、原项目core或实车代码。没有加入强化学习内容。']
    old=OUT/'archive_before_c1_revision/figs/README.md'
    if old.exists():
        shutil.copy2(old,OUT/'figs/EXPERIMENT_METHODS_BEFORE_REVISION.md')
    else:
        lines = [line for line in lines if 'EXPERIMENT_METHODS_BEFORE_REVISION.md' not in line]
    if not history.exists():
        lines = [line for line in lines if 'unchanged_data_verification.json' not in line]
        lines.append('未提供历史哈希清单。交付包内的 revision_integrity_manifest.json 用于后续完整性检查。')
    (OUT/'figs/README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    intro='# 第二章仿真结果图\n\n本组图为**简化运动学数值实验**。图2.7–2.9已换为C1；其余图使用原数据，六图宽14.6cm。C1三项指定验收均未达到，未调参凑数。\n\n请阅读 [更新说明与C1实测结果](figs/README.md) 和 [可复制题注](figs/CAPTIONS.zh-CN.md)。\n'
    (OUT/'README.md').write_text(intro,encoding='utf-8')
    for folder in ['figs','data','qa']:
        if (OUT / folder).exists(): shutil.copytree(OUT/folder,dest/folder,dirs_exist_ok=True)
    shutil.copy2(OUT/'README.md',dest/'README.md');p=dest/'plot'
    p.mkdir(parents=True, exist_ok=True)
    for name in ['simulate.py','plot_figures.py','plot_revision.py','run_c1.py','figure_font.py','validate_revision.py']:shutil.copy2(HERE/name,p/name)
    for name,module in [('replot_all.py','plot_revision'),('run_c1_scenario.py','run_c1'),('check_revision.py','validate_revision'),('check_results.py','validate_revision')]:
        body='"""C1 figure revision, 2026-11-23. Sources/fields: figs/README.md."""\nimport os\nfrom pathlib import Path\nos.environ["CHAPTER2_OUTPUT"]=str(Path(__file__).resolve().parents[1])\nfrom '+module+' import main\nif __name__=="__main__":main()\n'
        (p/name).write_text(body,encoding='utf-8')
    # Retain a hash baseline inside the portable package for subsequent checks.
    h={f.relative_to(dest).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in (dest/'data').glob('trajectory_*.csv')}
    for f in [p/'simulate.py',dest/'data/run_metrics.csv',dest/'data/candidates.csv']:h[f.relative_to(dest).as_posix()]=hashlib.sha256(f.read_bytes()).hexdigest()
    (dest/'data/revision_integrity_manifest.json').write_text(json.dumps(h,indent=2),encoding='utf-8')
    manifest={f.relative_to(dest).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in p.glob('*.py')}
    (dest/'data/source_manifest_revision.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(str(dest))
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    main(parser.parse_args().dest)
