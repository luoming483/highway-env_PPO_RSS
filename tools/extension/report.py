"""Build an offline Chinese-language handout from the measured supplementary trials."""
from pathlib import Path
import shutil
import pandas as pd

from simulation.planning.highway import OURS, PRIOR

BASE = Path(__file__).resolve().parents[2]/'runs/extension'
OUT = BASE/'handout'
LABELS = {
    'reference':'原始 IDM', 'linear':'全程线性', 'linear_history':'仅辨识期线性',
    'linear_execution':'仅执行期线性', 'signal_off':'关掉提前响应', 'signal_on':'统一提前响应',
    'noise':'感知噪声', 'delay':'延迟 200 ms', 'noise_delay':'噪声和延迟',
    'filtered':'噪声加 2 Hz 滤波', 'filtered_delay':'2 Hz 滤波加延迟',
    'filtered_20hz':'噪声加 20 Hz 滤波', 'filtered_20hz_delay':'20 Hz 滤波加延迟'}
METHODS = {OURS:'在线后验',PRIOR:'固定先验'}


def table(columns, rows):
    header = ''.join(f'<th>{name}</th>' for name in columns)
    body = ''.join('<tr>'+''.join(f'<td>{value}</td>' for value in row)+'</tr>' for row in rows)
    return f'<div class="wide"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def experiments(start):
    path = BASE/f'paired_{start}_40'
    summary = pd.read_csv(path/'summary.csv').set_index(['condition','method'])
    pairs = pd.read_csv(path/'paired.csv').set_index('condition')
    rows = []
    for name, label in LABELS.items():
        a, b = (summary.loc[name,m] for m in (OURS, PRIOR))
        p = pairs.loc[name]
        rows.append([label, int(b.safe_finish), int(a.safe_finish), int(a.runs-a.finished),
                     int(a.ttc_violations), int(a.aborts), int(p.both_finished),
                     f'{p.speed_delta:+.3f}', f'{p.braking_delta:+.2f}'])
    return table(('环境','先验达标','后验达标','提前停','TTC 低','中止','配对数','均速差','后车制动差'),rows)


def hee():
    df = pd.read_csv(BASE/'hee/summary.csv')
    df = df[df.length == 4.8].set_index('subset')
    adjusted = pd.read_csv(BASE/'hee/by_video.csv').set_index(['subset','model'])
    rows = []
    for key, name, source in [('all','全部','all'),('entry_speed_25.5_to_29.5','25.5–29.5','entry_speed'),
                              ('speed_22.975_to_28.656','22.975–28.656',None)]:
        r = df.loc[key]
        extra = ([f'{adjusted.loc[(source,m),"mae"]:.4f}' for m in
                  ('adjusted_prior','adjusted_posterior')] if source else ['—','—'])
        rows.append([name,int(r.events), *[f'{r[m]:.4f}' for m in ('cv','ridge','prior','posterior')], *extra])
    return table(('后车速度 m/s','事件数','匀速','岭回归','固定先验','冻结后验','校准先验','校准后验'),rows)


def carla():
    out = ''
    for folder, label in [('town04_rgb','Town04 高速公路实录'),('rgb','双车道直路相机实测'),
                          ('town04_physics','Town04 关闭图像输出的物理试验'),
                          ('physics','关闭图像输出的直路物理试验')]:
        path = BASE/'carla'/folder
        if not (path/'summary.csv').is_file():
            continue
        df = pd.read_csv(path/'summary.csv')
        rows, videos = [], []
        for r in df.itertuples():
            name = f'{r.seed}_{r.method}.mp4'
            order = {'before':'自车先行','after':'后车先行','none':'未跨线'}[r.order]
            state = '到达' if r.status == 'finished' else r.status
            rows.append([r.seed, METHODS[r.method], order, state, f'{r.rms_y:.3f}', f'{r.max_y:.3f}',
                         f'{r.gap:.2f}', f'{r.ttc:.2f}', r.sensor_contact_frames, f'{r.ticks_per_second:.1f}'])
            if r.rgb_frames and (path/name).is_file():
                dest = folder+'_'+name
                shutil.copyfile(path/name, OUT/dest)
                videos.append(f'<a href="{dest}">{METHODS[r.method]} · {order} · {r.rgb_frames} 帧</a>')
        out += f'<h3>{label}</h3>'
        if folder == 'town04_rgb' and (OUT/'Town04_comparison.mp4').is_file():
            out += ('<video controls playsinline preload="auto" src="Town04_comparison.mp4"></video>'
                    '<p class="note">两段按仿真时钟对齐。下方显示两车纵向坐标之差，不是车身净距。'
                    '先到达的画面停在终点，右侧继续播放。两边各有独立的实时规划和车辆控制。</p>')
            out += ('<p>同一初始场景里，左边红车先并线，用时 12.65 秒。右边让蓝车先过，用时 13.35 秒。'
                    '这 0.70 秒只代表本次场景。红车提速也可能需要蓝车多踩刹车，下一节把两者一起比较。</p>')
        if videos:
            out += '<p class="note">原始相机画面　'+'　/　'.join(videos)+'</p>'
        out += table(('场景','算法','顺序','行程','横向 RMS','最大偏差','净距','TTC','接触帧','步/秒'),rows)
    return out or '<p>尚无通过记录检查的 CARLA 试验。</p>'


def main():
    OUT.mkdir(exist_ok=True)
    trials = pd.concat([pd.read_csv(BASE/f'paired_{start}_40/trials.csv')
                        for start in (50000,90000)], ignore_index=True)
    failures = trials.loc[~trials.safe_finish].sort_values(['seed','condition','method'])
    failures.to_csv(OUT/'failures.csv', index=False, encoding='utf-8-sig')
    worst = failures.loc[failures.min_ttc.idxmin()]
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>高速换道 · 补充实验</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;color:#172d3c;font:16px/1.75 'Microsoft YaHei',sans-serif;background:#fafaf7}}
main{{max-width:1080px;padding:4vw 3vw 6vw;margin:auto}}header{{border-top:6px solid #137573;padding-top:18px}}
h1,h2,h3{{line-height:1.4}}h1{{font-size:clamp(26px,4vw,42px);margin:10px 0}}
h2{{margin:2.2em 0 .45em;border-top:1px solid #aebfbd;padding-top:1em}}
h3,b,small,a{{color:#066967}}p{{max-width:56em}}.wide{{overflow:auto}}table{{min-width:100%;border-collapse:collapse;
font-size:14px;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}th,td{{padding:7px 8px;
border-bottom:1px solid #d2dedc}}th:first-child,td:first-child{{text-align:left}}th{{background:#e1eeeb}}
figure{{margin:0}}.videos{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr));gap:12px}}
video{{width:100%;display:block}}figcaption,.note{{font-size:14px;color:#485d69;margin:.5em 0 1.1em}}
aside{{border-left:4px solid #b06527;padding:4px 14px;background:#f7eee1}}details{{margin:1.2em 0}}summary{{cursor:pointer}}
</style><main><header><small>高速换道研究　 /　第二章与第三章　 /　补充实验</small>
<h1>识别旁车风格，什么时候能帮助换道？</h1>
<p>同一组车，分别用固定先验和在线后验做决策。两者使用相同的博弈求解器和换道状态机。唯一的算法差异在于，后者会用刚才观察到的跟车行为更新驾驶风格概率。</p></header>
<h2>01　车辆能执行规划吗？</h2>
<p>看红色自车和目标车道的蓝色后车。红车先进入左道，说明它选择从蓝车前方汇入。蓝车先超过红车，说明红车等它通过再并线。视角随自车移动，判断顺序时请看两车的相对位置。</p>
{carla()}
<p>两张地图、4 个不同场景、两种算法，共 16 次无相机运行。挑选场景 60002 在两张地图各再跑两种方法并录像，合计 20 次。全部完成，未记录到自车接触。场景 80000 中，固定先验在直路选择自车先行，在 Town04 选择后车先行。两张地图的坡度、车辆预热及初始状态存在细微差别，暂时无法归因到单一因素。</p>
<p>在这台 RX 6500 XT 4 GB 电脑上，DirectX 11 开启相机后首帧超时，DirectX 12 完成录像。Town04 采用 Low、单路 960 × 540 相机，进程独占显存最高采样值 2,840 MiB，主循环约 89–90 步/秒，输出按仿真时钟以每秒 20 帧播放。采样间隔约 1.5 秒，可能漏掉瞬时峰值。</p>
<p class="note">CARLA 0.9.16，4 辆物理车，Town04 使用高速路的相邻两条车道。决策每 0.5 秒更新，控制和物理步长为 0.05 秒。横向 RMS 指自车偏离当前参考轨迹的均方根误差，单位为米。净距和 TTC 分别是用论文车身几何复算的最小值，单位为米和秒。接触帧来自自车碰撞传感器。步/秒是主循环墙钟吞吐量，20 步/秒对应实时。初始预观测取自数值仿真，运行中读取仿真器真值。相机仅用于展示。</p>
<h2>02　换掉旁车模型，收益还能保留多少？</h2>
<p>用新抽取的 160 个场景复查。原跟驰模型下，自车平均快了 0.318 m/s。只替换决策前的 4 秒跟驰历史，增益降至 0.020 m/s。只替换决策后的实际跟驰模型，仍有 0.280 m/s 的增益。</p>
<p>线性模型下，126 辆后车在预观测期几乎匀速。即使驾驶员想保持不同车距，也可能做出相同动作。现有估计器同时假设 IDM 跟驰规律，单靠这组试验无法分开信息不足和模型不匹配的影响。</p>
<p>关闭所有人的提前响应后，后验组换道中止从 2 次升到 17 次。自车真正侵入车道后，旁车仍会回应。这里检验的是打灯后是否提前让行，其他跟车偏好保持原样。</p>
<h2>03　观测不准时，会发生什么？</h2>
<p>每行各跑 160 对。达标要求跑完 320 米，在已执行轨迹上无碰撞、净距至少 5 米、TTC 至少 2 秒。提前停代表找不到通过检查的路径。中止代表撤回一次换道，之后可能继续行驶。表中提前停、TTC 低、中止三列均为后验组，计数可重叠。</p>
{experiments(90000)}
<p class="note">均速差（m/s）及后车制动差（负加速度平方对时间的积分，m²/s³）只统计双方均跑完的场景，方向为后验减先验。制动差为正，说明提速可能让后车承担更多制动。噪声仅作用于周车纵向位置与速度，标准差 0.5 m 和 0.3 m/s。延迟只作用于自车纵向控制。20 Hz 只提高决策后的采样率。</p>
<aside>2 Hz 滤波使提前停止从 12 次减到 4 次，同时有 3 次 TTC 低于 2 秒。即使 20 Hz 滤波加延迟组达到 157/160，也还有未达标的场景。保留原始默认配置。</aside>
<details><summary>查看原 160 个场景的完整对照表</summary>{experiments(50000)}</details>
<p>两批合计 {len(trials):,} 次运行中，{len(failures)} 次未达标，集中在 {failures.seed.nunique()} 个场景。
其中 {(failures.regime==3).sum()} 次来自短时距、近距离的第三类场景。最低 TTC 为 {worst.min_ttc:.3f} 秒，出现在场景 {worst.seed}。
<a href="failures.csv">下载所有未达标记录</a>。多种条件会重复命中同一场景，不能据此推算自然驾驶失败率。</p>
<h2>04　高速实车切入后，旁车真的会这样减速吗？</h2>
<p>用无人机轨迹确定一辆车切到后车前方的时刻。只用当时及之前的信息预测后车 1.6 秒后的速度。表中是速度平均绝对误差，单位为 m/s，越小越好。</p>
{hee()}
<p>冻结的 US-101 模型在全体事件上输给了匀速外推。尝试把预测的速度变化缩小至约四分之一到三分之一，每次用其他视频估计缩放比例，再预测整段留出视频。第三章初速范围内，校准后验的误差降至 0.6159 m/s，校准先验是 0.6247 m/s。改善主要来自调小反应幅度，风格概率的额外贡献较小。</p>
<p class="note">共 16 段原始视频，15 段提供事件。车道由 KML 推断，假设等效车长 4.8 m。25.5–29.5 m/s 为第三章初速范围，另一个区间为初筛。两者重叠，不能相加。数据提供方提示地图及观测存在误差。按视频交叉验证属于探索性分析，未将缩放值写入第三章控制器。</p>
<p class="note">来源为 <a href="https://github.com/boschresearch/hee_dataset">Bosch Highway Eagle Eye</a>，
<a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>。本研究进行了坐标投影、切入推断和误差统计，派生数据按同一许可提供。引用 Geiger &amp; Straehle，<a href="https://arxiv.org/abs/2008.07303">Learning Game-Theoretic Models of Multiagent Trajectories Using Implicit Layers</a>，AAAI 2021。</p>
</main></html>"""
    (OUT/'index.html').write_text(page, encoding='utf8')


if __name__ == '__main__':
    main()
