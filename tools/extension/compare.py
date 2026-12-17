"""Synchronize two original Town04 RGB streams with their own tick-level telemetry."""
import argparse
import json
from pathlib import Path
import subprocess

import pandas as pd

from simulation.planning.highway import OURS, PRIOR
from simulation.planning.model import DT, TTC
from simulation.planning.world import measure

BASE = Path(__file__).resolve().parents[2]/'runs/extension'
SOURCE = BASE/'carla/town04_rgb'
OUTPUT = BASE/'handout'
HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 720
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Main,Microsoft YaHei,37,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,4,0,0,0,1
Style: Meta,Microsoft YaHei,29,&H00D8DED2,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,4,0,0,0,1
Style: Value,Microsoft YaHei,33,&H00D3E379,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,4,0,0,0,1

[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""


def stamp(frame):
    cs = round(100*DT*frame)
    return f'0:00:{cs//100:02d}.{cs%100:02d}'


def track(path):
    rows = pd.read_csv(path.with_suffix('.csv'))
    output = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=width,height,nb_frames,r_frame_rate','-of','json',str(path.with_suffix('.mp4'))])
    info = json.loads(output)['streams'][0]
    if (info['width'], info['height'], int(info['nb_frames']), info['r_frame_rate']) != (
            960,540,len(rows),'20/1') or any(abs(t-i*DT)>1.e-6 for i,t in enumerate(rows.t)):
        raise ValueError(f'Unmatched recording and data for {method}')
    return rows


def running_ttc(data):
    rows = data.to_numpy()
    smallest = float('inf')
    for i in range(len(rows)):
        smallest = min(smallest, measure(rows[max(0,i-1):i+1], subdivisions=20).ttc)
        yield smallest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--safety',action='store_true')
    args = parser.parse_args()
    if args.safety:
        root = BASE.parent/'robust_v2'
        source = root/'carla/comparison/town04_rgb'
        output = root/'handout/Town04_safety.mp4'
        stems = [f'80027_{OURS}_{v}' for v in ('original','dual')]
    else:
        source = SOURCE
        output = OUTPUT/'Town04_comparison.mp4'
        stems = [f'60002_{m}' for m in (OURS,PRIOR)]
    output.parent.mkdir(parents=True,exist_ok=True)
    tracks = [track(source/stem) for stem in stems]
    n = max(map(len,tracks))
    labels = [HEADER]
    def add(i,j,style,x,y,text):
        labels.append(f'Dialogue: 0,{stamp(i)},{stamp(j)},{style},,0,0,0,,{{\\pos({x},{y})}}{text}\n')
    for index, data in enumerate(tracks):
        x = index*960
        title = (['原规划','改进规划'] if args.safety else ['在线后验','固定先验'])[index]
        add(0,n,'Main',x+32,42,title)
        if args.safety:
            add(0,n,'Meta',x+235,44,['按观测位置规划','考虑两车的测量误差'][index])
            min_ttc = list(running_ttc(data))
        else:
            add(0,n,'Meta',x+255,44,'根据跟车历史更新概率' if not index else '沿用初始风格概率')
        for i,r in enumerate(data.itertuples()):
            j = n if i == len(data)-1 else i+1
            end = i == len(data)-1
            add(i,j,'Value',x+695,44,('到达  ' if end else '计时  ')+f'{r.t:.2f} s')
            dx = r.x-r.adj_x
            add(i,j,'Meta',x+32,671,'红车速度')
            add(i,j,'Main',x+183,670,f'{3.6*r.v:.1f} km/h')
            if args.safety:
                add(i,j,'Meta',x+420,671,'至今最低 TTC')
                alert = r'{\c&H7894FF&}' if min_ttc[i]<TTC else ''
                flag = '  低于 2 秒' if alert else ''
                add(i,j,'Value',x+620,670,alert+f'{min_ttc[i]:.3f} s'+flag)
            else:
                add(i,j,'Meta',x+460,671,'纵向位置')
                add(i,j,'Value',x+612,670,('红车领先' if dx>=0 else '蓝车领先')+f'  {abs(dx):.1f} m')
    (source/'telemetry.ass').write_text(''.join(labels), encoding='utf-8-sig')
    graph = ';'.join(f'[{i}:v]tpad=stop_mode=clone:stop={n-len(t)}[s{i}]' for i,t in enumerate(tracks))
    graph += (';[s0][s1]hstack,pad=1920:720:0:86:color=0x112735,'
              'drawbox=x=958:y=0:w=4:h=720:color=0x304753:t=fill,ass=telemetry.ass')
    subprocess.run(['ffmpeg','-v','error','-y','-i',stems[0]+'.mp4','-i',stems[1]+'.mp4',
                    '-filter_complex',graph,'-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',
                    '-movflags','+faststart',str(output)],cwd=source,check=True)


if __name__ == '__main__':
    main()
