"""2026-11-23 revision, plots saved data only.
2.7-2.9: trajectory_C1_0_M1.csv: t,s,d,v,a,heading,length,width,t_s,T_l.
2.10/2.12: original run_metrics and trajectories; 2.11: original base candidates.
FV1 +0.12m is display-only. All experimental parameters remain unchanged.
"""
from pathlib import Path
import json,os
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,NullLocator
from figure_font import register
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('CHAPTER2_OUTPUT',ROOT/'runs/chapter2_1113'));DATA=OUT/'data';FIG=OUT/'figs'
mpl.rcParams.update({'font.family':[register()],'mathtext.fontset':'stix','axes.unicode_minus':True,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','font.size':9.5,'axes.labelsize':9.5,
 'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.fontsize':8.5,'axes.linewidth':.8,
 'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True})
# Flat-fill colors sampled from supplied Chapter figure 2.1.
COL={'EV':'#1B8A83','RV1':'#CC8B2C','FV1':'#2672A7','FV2':'#697987'}
LS={'EV':'-','RV1':'--','FV1':'-.','FV2':':'};MARK={'EV':'o','RV1':'s','FV1':'^','FV2':'D'}
METHODS=['M1','M2','M3'];MC=['#1B8A83','#CC8B2C','#8D9BA5']
NAMES={7:'lane_change_trajectory',8:'speed_accel',9:'safety_margin',10:'metrics_comparison',11:'candidate_tradeoff',12:'scenario_boxplots'}
def setup(ax,label=None):
    ax.set_axisbelow(True);ax.grid(axis='y',ls='--',lw=.5,alpha=.25)
    ax.xaxis.set_major_locator(MaxNLocator(5));ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
    if label:ax.text(-.12,1.04,label,transform=ax.transAxes,fontsize=10.5,fontweight='bold',fontfamily='Times New Roman')
def new(h,*args,**kwargs):return plt.subplots(*args,figsize=(14.6/2.54,h/2.54),layout='constrained',**kwargs)
def save(fig,n):
    FIG.mkdir(parents=True, exist_ok=True)
    name=f'fig2_{n}_{NAMES[n]}'
    if os.environ.get('CHAPTER2_FIGURE') and os.environ['CHAPTER2_FIGURE']!=f'fig2_{n}':plt.close(fig);return
    for ext in ['pdf','svg','png']:fig.savefig(FIG/f'{name}.{ext}',dpi=600)
    p=FIG/f'{name}.svg';p.write_text(p.read_text(encoding='utf-8').replace("'Thesis Times SimSun'","'Times New Roman', 'SimSun'"),encoding='utf-8')
    plt.close(fig);print(name,flush=True)
def pair(e,r):
    eh=(e.length*np.abs(np.cos(e.heading))+e.width*np.abs(np.sin(e.heading)))/2
    rh=(r.length*np.abs(np.cos(r.heading))+r.width*np.abs(np.sin(r.heading)))/2
    ey=(e.length*np.abs(np.sin(e.heading))+e.width*np.abs(np.cos(e.heading)))/2
    ry=(r.length*np.abs(np.sin(r.heading))+r.width*np.abs(np.cos(r.heading)))/2
    gap=np.abs(e.s-r.s)-eh-rh;closing=np.where(r.s>=e.s,e.v-r.v,r.v-e.v);active=np.abs(e.d-r.d)<ey+ry
    ttc=np.divide(gap,closing,out=np.full(len(e),np.nan),where=(gap>0)&(closing>1e-8))
    return np.asarray(gap),ttc,np.asarray(active),closing
def series(ax,g,field,vid):
    ax.plot(g.t,g[field],color=COL[vid],ls=LS[vid],lw=1.6 if vid=='EV' else 1.3,marker=MARK[vid],ms=4,markevery=8,label=vid)
def continuous_band(fig,axs,start,end):
    fig.canvas.draw();p0=axs[0].get_position();p1=axs[1].get_position();inv=fig.transFigure.inverted()
    x0=inv.transform(axs[0].transData.transform((start,0)))[0];x1=inv.transform(axs[0].transData.transform((end,0)))[0]
    for ax in axs:ax.patch.set_alpha(0)
    fig.add_artist(Rectangle((x0,p1.y0),x1-x0,p0.y1-p1.y0,transform=fig.transFigure,facecolor='gray',edgecolor='none',alpha=.10,zorder=-1))
    axs[0].text((start+end)/2,.97,'换道过程',ha='center',va='top',transform=axs[0].get_xaxis_transform(),fontsize=8.5)
def event_s(e,t):
    row=e[e.t<=t].iloc[-1];u=t-row.t
    return row.s+row.v*u+.5*row.a*u*u
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    raw=pd.read_csv(DATA/'trajectory_C1_0_M1.csv');cm=pd.read_csv(DATA/'run_metrics_C1.csv').iloc[0]
    raw=raw[raw.t<=cm.travel_time];tracks={v:g.reset_index(drop=True) for v,g in raw.groupby('vehicle')}
    e,r,f=tracks['EV'],tracks['RV1'],tracks['FV1']
    ts=float(e.t_s.dropna().iloc[0]);end=ts+float(e.T_l.iloc[0]);tmax=float(e.t.max())
    g,tt,active,closing=pair(e,r);gf,tf,activef,_=pair(e,f);first=float(e.t[active].iloc[0])
    fig,ax=new(7.5);setup(ax)
    for y in [0,3.5,7]:ax.axhline(y,color='#555555',lw=.6)
    ax.axhline(5.25,color='#aaaaaa',ls='--',lw=.6)
    ax.axvspan(float(e.s[active].iloc[0]),event_s(e,end),color=COL['RV1'],alpha=.12)
    handles=[]
    for vid in ['EV','RV1','FV1','FV2']:
        tr=tracks[vid];offset=.12 if vid=='FV1' else 0.
        line,=ax.plot(tr.s,tr.d+offset,color=COL[vid],ls=LS[vid],lw=1.6 if vid=='EV' else 1.3,label=vid,marker=MARK[vid],markevery=8,ms=4);handles.append(line)
        for row in tr.iloc[::5].itertuples():
            ax.add_patch(Rectangle((row.s-row.length/2,row.d+offset-row.width/2),row.length,row.width,angle=np.degrees(row.heading),rotation_point='center',edgecolor=COL[vid],facecolor=COL[vid] if vid=='EV' else 'none',alpha=.25 if vid=='EV' else .65,lw=.6))
    for tm,lab in [(ts,fr'$t_s={ts:.1f}$ s'),(end,fr'$t_s+T_l={end:.1f}$ s')]:
        x=event_s(e,tm);ax.vlines(x,1.75,5.25,color='black',ls=':',lw=.7);ax.text(x,6.7,lab,ha='center',fontsize=8.5)
    ax.set(xlim=(-30,float(f.s.max()+8)),ylim=(-1,8),xlabel=r'纵向位置 $s$ / m',ylabel=r'横向位置 $d$ / m')
    ax.legend(handles+[Patch(facecolor=COL['RV1'],alpha=.12)],['EV','RV1','FV1','FV2','横向过渡期'],ncol=3,frameon=False,loc='lower right');save(fig,7)
    fig,axs=new(9,2,1,sharex=True)
    for ax,label in zip(axs,['(a)','(b)']):setup(ax,label)
    for vid in ['EV','RV1','FV1']:series(axs[0],tracks[vid],'v',vid);series(axs[1],tracks[vid],'a',vid)
    axs[0].legend(frameon=False,ncol=3,loc='upper left',bbox_to_anchor=(0,1.28));axs[0].margins(y=.2);axs[1].margins(y=.35)
    for tm in [ts,end]:
        ix=int(np.argmin(abs(e.t-tm)));axs[0].plot(e.t[ix],e.v[ix],'o',color=COL['RV1'],ms=4)
        axs[0].annotate(f'{e.v[ix]:.1f}',(e.t[ix],e.v[ix]),xytext=(5,-13),textcoords='offset points',fontsize=8.5)
    ix=r.a.idxmin();amin=float(r.a[ix]);label=fr'$a_{{R,\min}}={amin:+.2f}$ m/s²'
    if amin>=0:label+='（后车未出现制动）'
    axs[1].axhline(0,color='black',ls='--',lw=.6)
    axs[1].annotate(label,(r.t[ix],amin),xytext=(-95,-17),textcoords='offset points',arrowprops={'arrowstyle':'-','lw':.6},fontsize=8.5)
    axs[0].set(ylabel=r'速度 $v$ / (m·s$^{-1}$)',ylim=(17,27))
    axs[1].set(ylabel=r'加速度 $a$ / (m·s$^{-2}$)',xlabel=r'时间 $t$ / s',xlim=(0,tmax),ylim=(-3,1.7))
    continuous_band(fig,axs,ts,end);save(fig,8)
    safety=pd.DataFrame(dict(t=e.t,g_RE=g,g_FE=gf,closing_RE=closing,ttc_RE=tt,lateral_overlap_RE=active,lateral_overlap_FE=activef,g_RE_active=np.where(active,g,np.nan),ttc_RE_active=np.where(active,tt,np.nan)))
    safety.to_csv(DATA/'C1_safety_series.csv',index=False,encoding='utf-8-sig')
    fig,axs=new(9,2,1,sharex=True)
    for ax,label in zip(axs,['(a)','(b)']):setup(ax,label);ax.axvspan(ts,end,color='gray',alpha=.1)
    axs[0].plot(e.t,np.where(~active,g,np.nan),color=COL['RV1'],ls=':',lw=.8,alpha=.55,label='EV–RV1（尚未重叠）')
    axs[0].plot(e.t,np.where(active,g,np.nan),color=COL['RV1'],ls='--',lw=1.3,marker='s',markevery=8,ms=4,label='EV–RV1（已重叠）')
    axs[0].plot(e.t,gf,color=COL['FV1'],ls='-.',lw=1.2,marker='^',markevery=8,ms=4,label='EV–FV1')
    axs[0].axhline(5,color='black',ls='--',lw=.6);ix=int(np.argmin(np.where(active,g,np.inf)))
    axs[0].plot(e.t[ix],g[ix],'v',ms=4,color=COL['RV1'])
    axs[0].annotate(fr'$g_{{\min}}={g[ix]:.2f}$ m',(e.t[ix],g[ix]),xytext=(10,19),textcoords='offset points',arrowprops={'arrowstyle':'-','lw':.6},fontsize=8.5)
    axs[0].legend(frameon=False,ncol=1,loc='lower left',bbox_to_anchor=(0,1.04),borderaxespad=0);axs[0].set_ylabel(r'投影净间距 $g$ / m')
    axs[1].plot(e.t,np.where(~active,tt,np.nan),color=COL['RV1'],ls=':',lw=.8,alpha=.55)
    axs[1].plot(e.t,np.where(active,tt,np.nan),color=COL['RV1'],ls='--',lw=1.3,marker='s',markevery=8,ms=4)
    axs[1].axhline(2,color='black',ls='--',lw=.6);axs[1].text(tmax-.1,3,r'$\mathrm{TTC}_{\min}=2$ s',ha='right',fontsize=8.5)
    axs[1].set(ylim=(0,float(np.nanmax(tt))*1.12),xlim=(0,tmax),xlabel=r'时间 $t$ / s',ylabel=r'碰撞时间 TTC / s');save(fig,9)
    cstats=dict(scenario='C1',road_observation_end=float(cm.travel_time),last_sample=tmax,start=ts,end=end,first_overlap_sample=first,transition_relative_start=first-ts,rear_a_min=amin,g_RE_min_active=float(g[active].min()),ttc_RE_min_active=float(np.nanmin(tt[active])),g_RE_projection_min_all=float(g.min()),ttc_RE_min_projection_only=float(np.nanmin(tt)),all_neighbors_ttc_min=float(cm.ttc_min),rear_overtakes_first_sample=float(e.t[r.s>e.s].iloc[0]),acceptance=dict(rear_brake=amin<=-2,ttc_2_to_4=2<=float(np.nanmin(tt[active]))<=4,gap_6_to_12=6<=float(g[active].min())<=12))
    metrics=pd.read_csv(DATA/'run_metrics.csv');batch=metrics[metrics.scenario.isin(['S1','S2','S3','S4'])].copy();peaks=[]
    for row in batch.itertuples():
        tr=pd.read_csv(DATA/f'trajectory_{row.scenario}_{row.seed}_{row.method}.csv');peaks.append(float(tr[(tr.vehicle=='RV1')&(tr.t<=row.travel_time)].a.abs().max()))
    batch['rear_abs_max']=peaks;batch.to_csv(DATA/'metrics_display_revision.csv',index=False,encoding='utf-8-sig')
    groups=[['g_min','ttc_min','rear_abs_max'],['jerk_rms','a_abs_max'],['travel_time','mean_speed']]
    labels=[[r'$g_{\min}\uparrow$',r'$\mathrm{TTC}_{\min}\uparrow$',r'$|a_R|_{\max}\downarrow$'],[r'$j_{\mathrm{RMS}}\downarrow$',r'$|a|_{\max}\downarrow$'],[r'$T_{\mathrm{trav}}\downarrow$',r'$\bar v\uparrow$']]
    fig,axs=new(13,2,3);summary=[]
    for ri,(subset,sub) in enumerate([('全部',batch),('S4 子集',batch[batch.scenario=='S4'])]):
        for ci,(fields,labs) in enumerate(zip(groups,labels)):
            ax=axs[ri,ci];setup(ax,f'({chr(97+ri*3+ci)})');ax.set_title(subset,fontsize=9.5,pad=10)
            for fi,field in enumerate(fields):
                pv=sub.pivot(index=['scenario','seed'],columns='method',values=field).replace([np.inf,-np.inf],np.nan).dropna();den=float(pv.M3.mean())
                for mi,m in enumerate(METHODS):
                    vals=pv[m].to_numpy();q1,median,q3=np.quantile(vals,[.25,.5,.75])
                    summary.append(dict(subset=subset,metric=field,method=m,n_paired=len(vals),mean=vals.mean(),median=median,q1=q1,q3=q3,iqr=q3-q1,denominator_M3_mean=den))
                    bp=ax.boxplot([vals/den],positions=[fi+(mi-1)*.24],widths=.20,patch_artist=True,manage_ticks=False,showfliers=True,medianprops={'color':'black','linewidth':1},flierprops={'marker':'o','markersize':2,'markerfacecolor':'none','markeredgewidth':.5},whiskerprops={'linewidth':.7},capprops={'linewidth':.7})
                    bp['boxes'][0].set(facecolor=MC[mi],hatch=['','/','.'][mi],alpha=.75,linewidth=.7)
            ax.axhline(1,color='black',ls='--',lw=.6);ax.set_xticks(np.arange(len(fields)),labs)
            if ci==0:ax.set_ylabel('归一化指标')
            ax.margins(x=.1)
    fig.legend(handles=[Patch(facecolor=c,hatch=h,label=m) for c,h,m in zip(MC,['','/','.'],METHODS)],loc='outside upper center',ncol=3,frameon=False);save(fig,10)
    pd.DataFrame(summary).to_csv(DATA/'metric_summary_revision.csv',index=False,encoding='utf-8-sig')
    cand=pd.read_csv(DATA/'candidates.csv');c=cand[(cand.scenario=='base')&(cand.method=='M1')];c=c[np.isfinite(c.total_cost)&np.isfinite(c.min_ttc)];den=c.total_cost.min()
    fig,ax=new(8.5);setup(ax)
    for m,col,mk in [('KEEP','#999999','s'),('LEFT','#2672A7','o'),('RIGHT','#CC8B2C','^')]:
        for good in [True,False]:
            sub=c[(c.maneuver==m)&(c.safe==good)];ax.scatter(sub.min_ttc,sub.total_cost/den,s=45,marker=mk,facecolor=col if good else 'none',edgecolor=col,lw=1)
    best=c[c.selected].iloc[0];ax.scatter(best.min_ttc,best.total_cost/den,s=150,marker='*',color='black',zorder=5)
    ax.annotate('最优方案',(best.min_ttc,best.total_cost/den),xytext=(-8,13),textcoords='offset points',ha='right',fontsize=9)
    hs=[Line2D([],[],color=col,marker=mk,ls='',label=lab) for col,mk,lab in [('#999999','s','保持'),('#2672A7','o','左换道'),('#CC8B2C','^','右换道')]]
    fig.legend(handles=hs,ncol=3,frameon=False,loc='outside upper center')
    hs2=[Line2D([],[],color='black',marker='o',ls='',label='实心＝通过复核'),Line2D([],[],color='black',marker='o',markerfacecolor='none',ls='',label='空心＝未通过')]
    ax.legend(handles=hs2,ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01));ax.set(xlim=(2.5,5.5),ylim=(.9,1.6),xlabel=r'最小碰撞时间 $\mathrm{TTC}_{\min}$ / s',ylabel=r'归一化总代价 $J/J_{\min}$');save(fig,11)
    fig,axs=new(10,2,2);m1=batch[batch.method=='M1'];boxstats=[]
    for ax,field,ylabel,panel in zip(axs.flat,['g_min','ttc_min','jerk_rms','travel_time'],[r'最小净间距 $g_{\min}$ / m',r'最小 TTC / s',r'$j_{\mathrm{RMS}}$ / (m·s$^{-3}$)',r'通行时间 $T_{\mathrm{trav}}$ / s'],['(a)','(b)','(c)','(d)']):
        setup(ax,panel);values=[m1[m1.scenario==s][field].dropna().values for s in ['S1','S2','S3','S4']]
        bp=ax.boxplot(values,tick_labels=['S1','S2','S3','S4'],widths=.55,patch_artist=True,showmeans=True,meanprops={'marker':'s','markerfacecolor':'white','markeredgecolor':'black','markersize':4},flierprops={'marker':'o','markerfacecolor':'none','markersize':4},medianprops={'color':'black'})
        for p,col,h in zip(bp['boxes'],['#1B8A83','#CC8B2C','#2672A7','#697987'],['','/','.','x']):p.set(facecolor=col,alpha=.6,hatch=h)
        ax.set_ylabel(ylabel)
        if field=='g_min':ax.axhline(5,color='black',ls='--',lw=.6)
        for sc,vals in zip(['S1','S2','S3','S4'],values):boxstats.append(dict(scenario=sc,metric=field,n=len(vals),median=float(np.median(vals)),q1=float(np.quantile(vals,.25)),q3=float(np.quantile(vals,.75))))
    save(fig,12);pd.DataFrame(boxstats).to_csv(DATA/'scenario_boxplot_statistics.csv',index=False,encoding='utf-8-sig')
    result=dict(C1=cstats,palette=COL,width_cm=14.6,base_font_pt=9.5,candidates=dict(selected_cost=float(best.total_cost),selected_ttc=float(best.min_ttc),plotted=len(c)))
    (DATA/'figure_statistics_revision.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=True,indent=2))
if __name__=='__main__':main()
