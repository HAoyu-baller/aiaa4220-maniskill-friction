"""Reformat the unchanged three-seed baseline learning data for report page 2."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(a.data)
d=d[d.arm=='B'].pivot(index='checkpoint_step',columns='training_seed',values='success_once').sort_index()*100
assert d.shape==(11,3) and d.columns.tolist()==[0,1,2]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,'savefig.facecolor':'white'})
fig,ax=plt.subplots(figsize=(6.5,2.1))
fig.subplots_adjust(left=.105,right=.985,bottom=.23,top=.96)
x=d.index.to_numpy()/1e6
mean=d.mean(axis=1).to_numpy();sd=d.std(axis=1,ddof=1).to_numpy()
ax.fill_between(x,mean-sd,mean+sd,color='#D0D0D0',alpha=.55,label='±1 seed SD')
for s,(c,mark,ls) in enumerate(zip(['#0072B2','#B35400','#00866B'],['o','s','^'],['-','--','-.'])):
    ax.plot(x,d[s],color=c,marker=mark,ls=ls,ms=3,lw=1,label=f'Seed {s}')
ax.plot(x,mean,color='#333333',marker='D',ms=3,lw=1.7,label='Three-seed mean')
ax.set(xlim=(0,1),ylim=(0,106),xticks=np.arange(0,1.01,.2),yticks=[0,25,50,75,100],
       xlabel='Training environment steps (millions)',ylabel='Success once (%)')
ax.tick_params(labelsize=8.5);ax.grid(alpha=.15);ax.set_axisbelow(True)
handles,labels=ax.get_legend_handles_labels()
order=[1,2,3,4,0]
ax.legend([handles[i] for i in order],[labels[i] for i in order],loc='lower right',
          frameon=False,ncol=2,fontsize=7.5,columnspacing=1.2)
for ext in ['png','pdf']:fig.savefig(a.out/f'figure1_baseline_compact.{ext}',dpi=400)
d.to_csv(a.out/'figure1_baseline_data_percent.csv')
