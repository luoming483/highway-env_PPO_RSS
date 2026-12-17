"""Paired analysis and offline Chinese report for the fixed second validation set."""
import shutil

import numpy as np
import pandas as pd

from simulation.planning.highway import OURS, PRIOR, run
from simulation.planning.robustness import Trial
from simulation.planning.calibrated import calibration
from tools.chapter3.run_experiment import cases
from tools.extension.report import table
from tools.extension.validation import OUT, CONFIGS, DUAL

ENV = {'noise':'未滤波噪声','noise_delay':'未滤波噪声和延迟','filtered':'滤波噪声',
       'filtered_delay':'滤波噪声和延迟','lead_brake':'再加前车减速'}
NAMES = {'original':'原规划','guard':'只补偿原车道前车','dual':'同时补偿两车'}


def match(data, new, reference):
    keys = ['condition','seed']
    def arm(pair):
        method,variant = pair
        part = data[(data.method==method)&(data.variant==variant)]
        result = part.set_index(keys).sort_index()
        if not result.index.is_unique:
            raise ValueError('Repeated seed within a treatment and condition')
        return result
    a,b = arm(new),arm(reference)
    pd.testing.assert_index_equal(a.index,b.index)
    result = pd.DataFrame(index=a.index)
    result['improved'] = a.safe_finish & ~b.safe_finish
    result['regressed'] = b.safe_finish & ~a.safe_finish
    result['both_finished'] = a.finished & b.finished
    result['success'] = a.safe_finish.astype(float)-b.safe_finish.astype(float)
    for k in ['speed','braking']:
        result[k]=(a[k]-b[k]).where(result.both_finished)
    return result.reset_index()


def interval(rows,metric):
    # Keep all perturbations of a scenario together in every bootstrap draw.
    group=rows.groupby('seed')[metric].agg(['sum','count'])
    picks=np.random.default_rng(20261217).integers(len(group),size=(10000,len(group)))
    counts=group['count'].to_numpy()[picks].sum(axis=1)
    sums=group['sum'].to_numpy()[picks].sum(axis=1)
    lo,hi=np.quantile(sums[counts>0]/counts[counts>0],[.025,.975])
    return rows[metric].mean(),lo,hi


def interval_text(rows,metric,factor=1):
    avg,lo,hi=interval(rows,metric)
    return f'{factor*avg:+.3f}，95% 区间 [{factor*lo:+.3f}, {factor*hi:+.3f}]'


def trace_stops(failures):
    pool = {c[1]: c for c in cases(40,170000)}
    logs = []
    for row in failures.itertuples():
        c = pool[row.seed]
        experiment = Trial(c[1], CONFIGS[row.condition], c[2])
        events = []
        result,_ = run(experiment.history(c[2:]), c[-1], OURS, calibration(),
                       experiment=experiment, refinement=DUAL, events=events)
        if result['status'] != row.status:
            raise ValueError('Failure replay mismatch')
        logs.extend(dict(seed=row.seed, condition=row.condition, **event) for event in events)
    return pd.DataFrame(logs)


def main():
    out = OUT/'handout'
    out.mkdir(exist_ok=True,parents=True)
    df=pd.read_csv(OUT/'confirmation_40/trials.csv')
    data=df[df.method==OURS]
    if len(data)!=2400 or not (data.groupby(['condition','variant']).size()==160).all():
        raise ValueError('Expected the complete five-condition 160-scene matrix')
    pair=match(data,(OURS,'dual'),(OURS,'original'))
    pair.to_csv(out/'paired.csv',index=False,encoding='utf-8-sig')
    failures=data[(data.variant=='dual')&~data.safe_finish].merge(
        pair[['condition','seed','regressed']],on=['condition','seed'],validate='one_to_one')
    failures.to_csv(out/'remaining.csv',index=False,encoding='utf-8-sig')
    trace_stops(failures).to_csv(out/'stop_history.csv',index=False,encoding='utf-8-sig')
    stats=[]
    for key, label in ENV.items():
        group=data[data.condition==key]
        sub=pair[pair.condition==key]
        stats.append([label,*[int(group[group.variant==v].safe_finish.sum()) for v in NAMES],
                      int(sub.improved.sum()),int(sub.regressed.sum()),int(sub.both_finished.sum()),
                      f'{sub.speed.mean():+.3f}'])
    stats.append(['合计',*[int(data[data.variant==v].safe_finish.sum()) for v in NAMES],
                  int(pair.improved.sum()),int(pair.regressed.sum()),int(pair.both_finished.sum()),
                  f'{pair.speed.mean():+.3f}'])
    second=table(['每项 160 场','原规划','只补偿前车','补偿两车','改善','退步','都跑完','均速差'],stats)
    summary=[]
    for name,label in NAMES.items():
        row=data[data.variant==name]
        summary.append([label,int((~row.finished).sum()),int(row.ttc_violation.sum()),
                        int(row.gap_violation.sum()),int(row.collision.sum()),
                        f'{row.min_gap.min():.3f}',f'{row.min_ttc.min():.3f}'])
    boundary=table(['后验组','提前停','TTC 越界','净距越界','碰撞','最低净距 m','最低 TTC s'],summary)
    triplet=df[df.condition.isin(['filtered','filtered_delay','lead_brake'])]
    effect=match(triplet,(OURS,'dual'),(PRIOR,'dual'))
    effect.to_csv(out/'style_effect.csv',index=False,encoding='utf-8-sig')
    phys=OUT/'carla/comparison'
    cars=pd.read_csv(phys/'town04_physics/summary.csv')
    video=pd.read_csv(phys/'town04_rgb/summary.csv').set_index('variant')
    if cars.duplicated(['variant','seed']).any() or len(cars)!=54:
        raise ValueError('Incomplete CARLA matched trials')
    rows=[]
    for key,label in NAMES.items():
        c=cars[cars.variant==key]
        rows.append([label,int(c.safe_finish.sum()),int((c.status!='finished').sum()),
                     f'{c.gap.min():.3f}',f'{c.ttc.min():.3f}',int(c.sensor_contact_frames.sum())])
    physical=table(['Town04 每组 18 场','达标','提前停','最低净距 m','最低 TTC s','自车接触帧'],rows)
    models=pd.read_csv(OUT/'hee/summary.csv')
    h=models[(models.length==4.8)&(models.subset=='speed')].set_index(['model','reference'])
    real=table(['预测方法','后车速度平均绝对误差 m/s'],[
        [label,f'{h.loc[key,field]:.4f}'] for label,key,field in (
            ('匀速外推',('posterior','cv'),'reference_mae'),('冻结后验',('posterior','cv'),'mae'),
            ('高速校准先验',('adjusted_posterior','adjusted_prior'),'reference_mae'),
            ('高速校准后验',('adjusted_posterior','cv'),'mae'),
            ('减弱低变化历史的权重',('adjusted_tempered','adjusted_posterior'),'mae'),
            ('高速岭回归',('local_style','local'),'reference_mae'),
            ('高速岭回归加风格时距',('local_style','local'),'mae'))])
    for src,dst in [(OUT/'hee/summary.csv','hee.csv'),(phys/'town04_physics/summary.csv','carla.csv'),
                    (OUT/'confirmation_40/trials.csv','trials.csv')]:
        shutil.copyfile(src,out/dst)
    html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>换道过程中的感知误差与安全余量</title>
<style>
*{{box-sizing:border-box}}body{{background:#f6f8f8;color:#142d39;font:16px/1.8 'Microsoft YaHei',sans-serif;margin:0}}
main{{max-width:1080px;margin:auto;padding:36px 4% 65px}}header{{border-top:6px solid #167267;padding-top:18px}}
h1,h2{{line-height:1.4}}h1{{font-size:clamp(26px,3.6vw,38px);margin:12px 0}}h2{{font-size:25px;margin:40px 0 12px;border-top:1px solid #becfcf;padding-top:20px}}
small,a,b{{color:#106b62}}p{{max-width:58em}}video{{width:100%;display:block;background:#112735}}
.note{{color:#46606c;font-size:14px}}.wide{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;
background:white;font-size:15px;text-align:right;white-space:nowrap}}th,td{{padding:8px 10px;border-bottom:1px solid #d9e5e4}}
th{{background:#deecea}}th:first-child,td:first-child{{text-align:left}}aside{{background:#fbefdf;padding:14px 18px;border-left:4px solid #bf6f23}}
</style><main><header><small>高速换道研究　 /　第二章与第三章　 /　第二轮验证</small>
<h1>蓝车刚刚超过去，红车该什么时候并线？</h1>
<p>红车要同时看两辆车。还没完全离开原车道时，要给前面的慢车留出距离。蓝车刚从左侧超车时，要确认它确实已走远。测量稍有误差，这两步都可能判断得太乐观。</p></header>
<video src="Town04_safety.mp4" controls playsinline preload="auto"></video>
<p class="note">左侧按原方法规划，右侧把两辆车的测量误差计入规划。两次闭环独立运行，按仿真时钟同步。右下角是从起点到当前帧的最低 TTC，出现过的最低值会一直保留。先到达的画面停在末帧。</p>
<p>在场景 80027 中，两边都让蓝车先行。原规划的最低 TTC 为 <b>{video.loc['original','ttc']:.3f} 秒</b>，改进后为 <b>{video.loc['dual','ttc']:.3f} 秒</b>。TTC 表示以当前相对速度继续接近，距离接触还有多久。低于 2 秒触发论文判定的越界，这次没有发生碰撞。</p>
<h2>01　先复现问题，再换场景验证</h2>
<p>上轮 211 次未达标记录均复现。54 次 TTC 越界都与原车道前车有关。只对它留出余量后，211 次中 206 次达标。第一批新场景又发现，红车有时会离刚刚超车的蓝车太近。因此在蓝车先行、红车尚未进入目标车道时，也按蓝车可能更靠后的位置做规划。</p>
<p>下表使用第二批 160 个新场景。每个场景各测 5 种干扰，共 800 次。三列达标数都使用在线后验。必须跑完 320 米、无碰撞、净距至少 5 米且 TTC 至少 2 秒才算达标。</p>
{second}
<p class="note">改善与退步按同一场景比较两车补偿与原规划。均速差只统计双方都跑完的场景，单位为 m/s。噪声标准差为位置 0.5 米和速度 0.3 m/s。滤波频率 2 Hz。延迟为自车纵向指令推迟 200 毫秒。最后一行干扰在滤波和延迟基础上增加前车以 1 m/s² 减速 1 秒。</p>
<p>达标率变化为 {interval_text(pair,'success',100)} 个百分点。配对均速变化为 {interval_text(pair,'speed')} m/s。区间按场景整组重采样，同一场景的五次运行保留在一起。速度下降约 1.30 km/h。</p>
{boundary}
<p class="note">各类失败可能重叠。提前停止代表求解器找不到通过检查的路径，只核查停止前的轨迹。达标与完成换道分开统计。<a href="trials.csv">逐次记录</a>　<a href="paired.csv">配对差值</a></p>
<aside>改进后仍有 4 次提前停止，集中在 170033 和 200014。场景 200014 的未滤波噪声组和前车减速组原本能通过，改进后却提前停止。4 次都在第 2.5 秒触发中止，返回路径也未通过检查，其中 3 次车身中心已到车道分界线。<a href="remaining.csv">查看四次失败</a>　<a href="stop_history.csv">逐次决策过程</a></aside>
<h2>02　CARLA 能执行这些规划吗？</h2>
{physical}
<p>18 个场景包含 4 个原演示场景、8 个上轮困难场景、2 个净距边界案例和 4 个第二批新场景。每个场景各用三种规划独立运行。另录制 80027 的三次重复试验，仅用于展示。<a href="carla.csv">物理闭环记录</a></p>
<p class="note">CARLA 0.9.16，Town04，4 辆物理车。每 0.5 秒重新规划，20 Hz 控制。对仿真器状态加噪并滤波，纵向指令延迟 200 毫秒。预观测使用数值模拟，摄像机只录像。净距和 TTC 用论文车身几何复算，另用自车碰撞传感器记录接触。只覆盖少量指定场景。</p>
<h2>03　第二章的风格概率还有多少贡献？</h2>
<p>在 HEE 数据中，99 个切入事件的后车速度落在 25.5–29.5 m/s。每次留出一段视频，用其他视频拟合，预测切入 1.6 秒后的速度。误差越小越好。</p>
{real}
<p>高速校准后验比校准先验少约 0.009 m/s 的误差。给高速岭回归加入估计时距，几乎没有收益。对 85 个历史速度变化较小的事件，校准后验误差为 0.4810 m/s，匀速外推仅为 0.4283 m/s。这 85 个从全部 366 个事件筛选，与上面的速度组有交集。</p>
<p>在第三章，保持两车误差补偿一致，汇总三种带滤波的环境。在线后验相对固定先验的配对均速变化为 {interval_text(effect,'speed')} m/s，后车制动负担变化为 {interval_text(effect,'braking')} m²/s³。后者是负加速度平方的时间积分，正值表示后车需要更多制动。<a href="style_effect.csv">风格对照</a></p>
<p>建议将误差补偿作为独立的规划改进。高速校准与弱信息时的后验调整保留为实验项。现有结果不足以把安全改善归因于风格识别。</p>
<p class="note">真实数据来自 <a href="https://github.com/boschresearch/hee_dataset">Bosch Highway Eagle Eye</a>。引用 Geiger 与 Straehle，<a href="https://arxiv.org/abs/2008.07303">AAAI 2021</a>。按车道地图推断切入，等效车长取 4.8 米。投影、筛选和统计派生数据沿用 <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>。<a href="hee.csv">车长敏感性与留出误差</a></p></main></html>"""
    (out/'index.html').write_text(html,encoding='utf8')


if __name__ == '__main__':
    main()
