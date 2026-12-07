"""Build briefing figures from the archived nominal curves and held-out seed outcomes."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image


import argparse
parser = argparse.ArgumentParser(description="Render two report figures using recomputed tables")
parser.add_argument("--out", type=Path, required=True)
FIG = parser.parse_args().out.resolve()
ROOT = FIG
SOURCES = [FIG / name for name in ("nominal_learning_curve_per_seed.csv", "nominal_auc_and_runtime_per_seed.csv", "five_k_per_seed.csv", "five_k_summary.csv")]
ARMS = ('B','M','A')
LABELS = {'B':'B · nominal', 'M':'M · wide', 'A':'A · narrow'}
COLORS = {'B':'#006B9E','M':'#A94800','A':'#00785C'}
LINES = {'B':'-', 'M':'--', 'A':'-.'}
MARKS = {'B':'o','M':'s','A':'^'}
SEED_MARKS = ['o','^','s']
STEPS = np.arange(0,1000001,100000)
INK = '#253444'
LIGHT = '#D6DFE4'


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, stem):
    fig.savefig(FIG/f'{stem}.pdf',facecolor='white')
    fig.savefig(FIG/f'{stem}.png',dpi=350,facecolor='white')
    with Image.open(FIG/f'{stem}.png') as im:
        assert all(px==255 for px in im.getchannel('A').getextrema()) if 'A' in im.getbands() else True
        assert min(im.info['dpi'])>=349
    plt.close(fig)


def learning():
    records=rows(SOURCES[0]); auc_records=rows(SOURCES[1])
    assert len(records)==99 and len(auc_records)==9
    data={}; auc={}
    for arm in ARMS:
        curves=[]
        for seed in range(3):
            rr=sorted([r for r in records if r['arm']==arm and int(r['training_seed'])==seed],
                      key=lambda r:int(r['checkpoint_step']))
            assert [int(r['checkpoint_step']) for r in rr]==STEPS.tolist()
            assert all(int(r['episodes'])==100 for r in rr)
            curves.append([100*float(r['success_once']) for r in rr])
        data[arm]=np.array(curves); auc[arm]=((data[arm][:, :-1] + data[arm][:, 1:]) * (np.diff(STEPS) / 2)).sum(axis=1) / 1e6
        ref=sorted([r for r in auc_records if r['arm']==arm],key=lambda r:int(r['training_seed']))
        assert np.allclose(auc[arm],[100*float(r['auc_success_once']) for r in ref],atol=1e-10,rtol=0)
    fig,(ax,auc_ax)=plt.subplots(1,2,figsize=(7.4,3.05),gridspec_kw={'width_ratios':[2.25,1]})
    fig.subplots_adjust(left=.085,bottom=.29,top=.85,right=.91,wspace=.42)
    ax.set_title('Nominal success during training',loc='left',pad=9)
    for arm in ARMS:
        samples=data[arm]; mu=samples.mean(0); sd=samples.std(0,ddof=1)
        ax.fill_between(STEPS/1e6,mu-sd,mu+sd,color=COLORS[arm],alpha=.11,lw=0)
        ax.plot(STEPS/1e6,mu,color=COLORS[arm],ls=LINES[arm],marker=MARKS[arm],ms=3.6,lw=1.55,label=LABELS[arm])
    ax.set(xlim=(-.012,1.015),ylim=(-2,108),xticks=np.arange(0,1.01,.2),yticks=[0,25,50,75,100],
           xlabel='Training steps (millions)',ylabel='Success at least once (%)')
    ax.grid(axis='y',color=LIGHT,lw=.6)
    auc_ax.set_title('Normalized AUC',loc='left',pad=9)
    for idx,arm in enumerate(ARMS):
        y=2-idx
        for seed,offset in enumerate([-.09,0,.09]):
            auc_ax.scatter(auc[arm][seed],y+offset,marker=SEED_MARKS[seed],s=22,color='white',
                           edgecolor=COLORS[arm],lw=.9,zorder=3)
        ux=auc[arm].mean()
        auc_ax.plot([ux,ux],[y-.19,y+.19],lw=2.2,color=INK,zorder=4,solid_capstyle='round')
        auc_ax.text(1.045,y,f'{ux:.2f}',ha='left',va='center',fontsize=8.2,color=INK,transform=auc_ax.get_yaxis_transform())
    auc_ax.set(xlim=(79.8,92.7),ylim=(-.45,2.5),xticks=[80,85,90],yticks=[2,1,0],yticklabels=ARMS,
               xlabel='Time-averaged success (%)')
    auc_ax.tick_params(axis='y',length=0)
    auc_ax.grid(axis='x',color=LIGHT,lw=.5);auc_ax.spines['left'].set_visible(False)
    handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,loc='lower left',ncol=3,
        bbox_to_anchor=(.082,.005),frameon=False,columnspacing=1.7,handlelength=2.3)
    fig.text(.64,.047,'Shading spans ±1 seed SD (n = 3).',fontsize=8.2,color=INK)
    save(fig,'01_learning_auc')
    return {a:auc[a].tolist() for a in ARMS}


def endpoint():
    end=rows(SOURCES[2]);ref=rows(SOURCES[3]); assert len(end)==9
    fig,axes=plt.subplots(1,2,sharex=True,sharey=True,figsize=(7.4,2.9))
    fig.subplots_adjust(left=.073,right=.965,top=.84,bottom=.30,wspace=.27)
    for ax,metric,title in zip(axes,['success_once','success_at_end'],['Reached at least once','Successful at step 50']):
        ax.set_title(title,loc='left',pad=8)
        for idx,arm in enumerate(ARMS):
            y=2-idx
            rr=sorted([r for r in end if r['arm']==arm],key=lambda r:int(r['training_seed']))
            assert [int(r['training_seed']) for r in rr]==[0,1,2]
            vals=np.array([100*float(r[metric]) for r in rr])
            check=next(r for r in ref if r['arm']==arm and r['metric']==metric)
            assert abs(vals.mean()-100*float(check['mean']))<1e-9
            assert abs(vals.std(ddof=1)-100*float(check['sample_sd']))<1e-9
            for seed,offset in enumerate([-.115,0,.115]):
                ax.scatter(vals[seed],y+offset,s=31,marker=SEED_MARKS[seed],facecolor='white',
                           edgecolor=COLORS[arm],linewidth=1.1,zorder=3)
            u=vals.mean()
            ax.plot([u,u],[y-.21,y+.21],lw=2.6,color=INK,zorder=4)
            ax.text(-6,y,f'{u:.2f}',ha='right',va='center',fontsize=8.3,color=INK)
        ax.set(xlim=(-20,103),ylim=(-.55,2.45),xticks=[0,25,50,75,100],yticks=[2,1,0],yticklabels=ARMS,
               xlabel='Success (%)')
        ax.tick_params(axis='y',length=0,labelleft=True)
        ax.grid(axis='x',color=LIGHT,lw=.6);ax.spines['left'].set_visible(False)
    keys=[Line2D([],[],marker=m,linestyle='',markerfacecolor='white',markeredgecolor=INK,
                 markersize=5,label=f'Seed {i}') for i,m in enumerate(SEED_MARKS)]
    keys.append(Line2D([],[],marker='|',markersize=10,markeredgewidth=2,linestyle='',color=INK,label='Mean'))
    fig.legend(handles=keys,loc='lower center',bbox_to_anchor=(.5,.00),ncol=4,frameon=False,
               handletextpad=.4,columnspacing=1.6)
    save(fig,'02_heldout_endpoints')


def main():
    FIG.mkdir(exist_ok=True)
    with mpl.rc_context({'font.family':'DejaVu Sans','font.size':8.8,'axes.titlesize':11.2,'axes.titleweight':'bold',
                         'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':INK,'axes.edgecolor':INK,
                         'xtick.color':INK,'ytick.color':INK,'axes.axisbelow':True,'axes.linewidth':.7,
                         'text.color':INK,'pdf.fonttype':42,'ps.fonttype':42}):
        auc=learning();endpoint()
    metadata={'scope':'AIAA4220 research briefing. No smoothing. Separated development and final data.',
              'sources_sha256':{str(p.relative_to(ROOT)):sha(p) for p in SOURCES},
              'fig1':'Nominal dev bank 20000. Each checkpoint uses 100 common initial states for all 50 steps. Curves show mean ± one sample SD across three training seeds (0,1,2). AUC is trapezoidal on 11 checkpoints divided by 1M steps. AUC points denote seed0 circle, seed1 triangle and seed2 square; dark tick and numeric label denote their arithmetic mean.',
              'fig2':'Heldout bank 40000. Each seed endpoint is the equal-weight mean across k=.5,.75,1,1.25,1.5 with 100 common initial states per k. Each plot displays 3 seed values, their arithmetic mean (tick and label), and a 0–100% scale. Distinct from first figure’s development-learning endpoint.',
              'auc_success_once_percent_by_seed':auc,
              'reference':'Kassis, Agarwal, He, Patel & Brueckner (2026), Scientific Agent Skills, https://doi.org/10.48550/arXiv.2609.00065',
              'files':{p.name:sha(p) for p in sorted(FIG.glob('*')) if p.suffix in ['.pdf','.png']}}
    (FIG/'evidence_figure_provenance.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    main()
