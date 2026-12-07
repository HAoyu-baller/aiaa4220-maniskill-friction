from pathlib import Path
import json,argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--data-root',type=Path,default=ROOT)
p.add_argument('--output-dir',type=Path,default=ROOT/'figures')
p.add_argument('--frames-root',type=Path,default=ROOT/'demo_audit/source_frames')
args=p.parse_args()
OUT=args.output_dir;OUT.mkdir(parents=True,exist_ok=True)
CASES=pd.read_csv(args.data_root/'kinematic_audit/presentation_case_timeseries.csv')
SEEDS=pd.read_csv(args.data_root/'trajectory_audit/elevation_per_seed.csv')
REWARD=pd.read_csv(args.data_root/'mechanism_audit/reward_decomposition_seeds.csv')
COL={'B':'#0072B2','M':'#B35400','A':'#00866B'}
STYLE={'B':'-','M':'--','A':'-.'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,
    'axes.titlesize':9,'axes.titleweight':'bold','axes.spines.top':False,
    'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none',
    'savefig.facecolor':'white','figure.facecolor':'white'})

def export(fig,name):
    for ext in ['png','pdf']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=400)
    plt.close(fig)

# Main report: one unchanged replay frame and the same episode's geometry.
frame=args.frames_root/'s1_scene005_A_step50.png'
fig=plt.figure(figsize=(6.5,2.35),layout='constrained')
gs=fig.add_gridspec(1,2,width_ratios=[1,1.25])
ax=fig.add_subplot(gs[0]);ax.imshow(Image.open(frame).crop((0,144,512,512)));ax.axis('off')
ax.set_title('(a) A, seed 1, scene 5: step 50',loc='left',fontsize=8.7)
ax=fig.add_subplot(gs[1])
d=CASES.query('method=="A" and seed==1')
ax.axvspan(18,32,color='#E6E9ED',alpha=.8,zorder=0)
ax.plot(d.step,d.cube_height_mm,color='#303B48',label='Cube centre',lw=1.7)
ax.plot(d.step,d.clearance_mm,color=COL['A'],ls='--',label='Lowest vertex',lw=1.7)
ax.axhline(25,color='#6B7280',ls=':',lw=1)
ax.text(1,26.5,'25 mm success-height limit',fontsize=6.7,color='#555F6B')
ax.axhline(0,color='#BDC3C9',lw=.6)
ax.set(xlim=(0,50),ylim=(-3,62),xlabel='Control step',ylabel='Height above table plane (mm)')
ax.set_title('(b) Centre height versus lowest vertex',loc='left',fontsize=8.3)
ax.text(25,58,'XY inside target',ha='center',fontsize=6.8,color='#5B6470')
ax.legend(loc='upper left',bbox_to_anchor=(0.0,.87),fontsize=7,frameon=False)
export(fig,'figure4_grasp_like_case')

# Population evidence: dots are the three trained seeds, never frame-level CIs.
fig,axes=plt.subplots(1,2,figsize=(6.5,2.75),layout='constrained')
for ax,metric,title in zip(axes,
    ['sustained5_clearance_gt_2mm','end_clearance_gt_2mm'],
    ['Sustained geometric elevation','Elevated at step 50']):
    for j,m in enumerate('BMA'):
        v=SEEDS.query('method==@m').sort_values('seed')[metric].to_numpy()*100
        for s,(y,mark) in enumerate(zip(v,['o','^','s'])):
            ax.scatter(j+(s-1)*.12,y,marker=mark,s=32,facecolor='white',edgecolor=COL[m],linewidth=1.2,zorder=3)
        ax.plot([j-.24,j+.24],[v.mean()]*2,color=COL[m],lw=2)
    ax.set(xticks=range(3),xticklabels=['B nominal','M wide','A narrow'],ylim=(0,20),ylabel='Episodes (%)')
    ax.set_title(title,loc='left');ax.yaxis.grid(True,alpha=.18)
axes[0].text(.02,.97,'Lowest vertex > 2 mm\nfor ≥ 5 consecutive sampled states',transform=axes[0].transAxes,va='top',fontsize=7)
axes[1].text(.02,.97,'Lowest vertex > 2 mm\nat the final recorded state',transform=axes[1].transAxes,va='top',fontsize=7)
fig.supxlabel('Each symbol: one training seed, 500 episodes; bar: three-seed mean. Elevation ≠ verified grasp.',fontsize=7)
export(fig,'sustained_elevation_seeds')

fig,axes=plt.subplots(2,3,figsize=(8,4.4),layout='constrained')
for row,seed in enumerate([1,2]):
    for col,(key,label) in enumerate([
        ('cube_height_mm','Cube centre height (mm)'),
        ('finger_sum_mm','Sum of finger joint positions (mm)'),
        ('tcp_cube_distance_mm','Tool–cube distance (mm)')]):
        ax=axes[row,col]
        for m in 'BMA':
            d=CASES.query('seed==@seed and method==@m')
            ax.plot(d.step,d[key],color=COL[m],ls=STYLE[m],lw=1.5,label=m)
        ax.set(xlim=(0,50),xlabel='Control step',ylabel=label)
        if col==0:ax.axhline(25,color='#7A818B',ls=':',lw=1)
        ax.set_title(f'Case {row+1}: seed {seed}, scene {[5,35][row]}',fontsize=8)
        ax.grid(alpha=.14)
        if row==0 and col==2: ax.legend(frameon=False,fontsize=8)
fig.supxlabel('All matched B/M/A trajectories are shown. Joint coordinates and co-motion do not measure contact forces.',fontsize=8)
export(fig,'case_kinematics')

fig,ax=plt.subplots(figsize=(6.5,2.8),layout='constrained')
means=REWARD.groupby('method').mean(numeric_only=True).reindex(list('BMA'))
x=np.arange(3)
a=means.success_frame_contribution.to_numpy();b=means.nonsuccess_shaping_contribution.to_numpy()
ax.bar(x,a,width=.55,color='#536B81',label='Successful-state reward contribution')
ax.bar(x,b,bottom=a,width=.55,color='#DFE5EA',edgecolor='#536B81',hatch='///',label='Unsuccessful-state shaping contribution')
for j in range(3):
    ax.text(j,a[j]/2,f'{a[j]:.2f}',ha='center',va='center',color='white',fontsize=10)
    ax.text(j,a[j]+b[j]/2,f'{b[j]:.2f}',ha='center',va='center',fontsize=9)
    ax.text(j,a[j]+b[j]+.8,f'{a[j]+b[j]:.2f}',ha='center',fontsize=9,fontweight='bold')
ax.set(xticks=x,xticklabels=['B nominal','M wide','A narrow'],ylabel='Mean 50-step return',ylim=(0,45))
ax.set_title('A’s return deficit mainly corresponds to fewer successful steps',loc='left',fontsize=9)
ax.legend(loc='upper right',fontsize=6.7,frameon=False)
ax.yaxis.grid(True,alpha=.15);ax.set_axisbelow(True)
export(fig,'reward_decomposition')

manifest={'exploratory':True,'new_training':False,'new_evaluation_episodes':0,
    'replication':'3 trained seeds per method; 5 equally weighted friction conditions; 100 shared scenes/cell',
    'frame_source':str(frame),'image_processing':'Source frame cropped to (0,144,512,512) to remove top letterboxing; no contrast enhancement or scene editing.',
    'sources':['kinematic_audit/presentation_case_timeseries.csv','trajectory_audit/elevation_per_seed.csv','mechanism_audit/reward_decomposition_seeds.csv'],
    'figures':[p.name for p in OUT.glob('*')], 'dpi':400}
(OUT/'figure_manifest.json').write_text(json.dumps(manifest,indent=2))
