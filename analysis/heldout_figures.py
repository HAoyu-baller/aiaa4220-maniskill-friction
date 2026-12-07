"""Publication-sized figures for the sealed 100-scene evaluation."""
import json
from pathlib import Path
import statistics
import subprocess

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

ARMS = ("B", "M", "A")
KS = (.5,.75,1.,1.25,1.5)
COLORS = {"B":"#006DAA","M":"#AD4D00","A":"#007B59"}
MARKERS = {"B":"o","M":"s","A":"^"}
STYLES = {"B":"-","M":"--","A":"-."}
LABELS = {"B":"B   Nominal", "M":"M   Wide", "A":"A   Narrow"}
METRICS = ("success_once","success_at_end","return")
TITLES = ("Success at least once","Success at step 50","Episode return")
UNITS = ("Success (%)","Success (%)","Normalized-dense episode return")
PAIRS = ("M_minus_B","A_minus_M","A_minus_B")
SEED_COLORS = ("#006DAA", "#AD4D00", "#007B59")


def axes_style(ax):
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y", color="#dfe3e7", linewidth=.7)
    ax.set_axisbelow(True)


def new_fig(n, title, subtitle, h):
    fig, axs = plt.subplots(1,n,figsize=(4.05*n,h), squeeze=False)
    fig.subplots_adjust(left=.075, right=.985, top=.74, bottom=.26, wspace=.34)
    fig.text(.075,.956,title,ha="left",va="top",fontsize=15.5,fontweight="semibold")
    fig.text(.075,.879,subtitle,ha="left",va="top",fontsize=9.8,color="#354453")
    for ax in axs.flat: axes_style(ax)
    return fig, axs[0]


def arm_legend(fig):
    handles=[Line2D([],[],color=COLORS[a],linestyle=STYLES[a],marker=MARKERS[a],label=LABELS[a])
             for a in ARMS]
    fig.legend(handles=handles,loc="lower left",bbox_to_anchor=(.065,.08),ncol=3,fontsize=9,
               frameon=False,columnspacing=2.1,handlelength=3)


def export(fig, out, stem):
    fig.savefig(out/f"{stem}.png",dpi=300,facecolor="white")
    fig.savefig(out/f"{stem}.pdf",facecolor="white")
    plt.close(fig)
    with Image.open(out/f"{stem}.png") as img:
        dpi=img.info.get("dpi",[])
        assert dpi and abs(dpi[0]-300)<.1 and abs(dpi[1]-300)<.1
        assert "A" not in img.mode or img.getchannel("A").getextrema()==(255,255)
        dimensions=list(img.size)
    pdf = subprocess.run(["pdfinfo",str(out/f"{stem}.pdf")],capture_output=True,text=True,check=True)
    assert any(line.startswith("Pages:") and line.split()[-1]=="1" for line in pdf.stdout.splitlines())
    fonts=subprocess.run(["pdffonts",str(out/f"{stem}.pdf")],capture_output=True,text=True,check=True)
    assert len(fonts.stdout.splitlines())>2
    assert all("yes" in line for line in fonts.stdout.splitlines()[2:])
    return dict(stem=stem,png_dimensions=dimensions,png_dpi=list(dpi),pdf_pages=1,
                fonts=fonts.stdout.splitlines()[2:])


def responses(out,data):
    fig,axs=new_fig(3,"Friction response on the held-out scenes",
        "100 common initial states at each friction level   ·   50 control steps   ·   Final 1M-step models",4.75)
    source={(r["arm"],r["metric"],r["k"]):r for r in data}
    for j,(ax,m) in enumerate(zip(axs,METRICS)):
        scale=100 if j<2 else 1
        ext=[]
        for a in ARMS:
            y=np.array([source[a,m,k]["mean"]*scale for k in KS])
            sd=np.array([source[a,m,k]["sample_sd"]*scale for k in KS])
            ax.fill_between(KS,y-sd,y+sd,color=COLORS[a],alpha=.105,linewidth=0)
            ax.plot(KS,y,color=COLORS[a],linestyle=STYLES[a],marker=MARKERS[a],lw=1.9,ms=5)
            ext.extend(y-sd);ext.extend(y+sd)
        if j<2:
            ax.set_ylim(min(-1,min(ext)-1),max(102,max(ext)+1))
            ax.set_yticks([0,25,50,75,100])
        ax.set(title=TITLES[j],xlabel="Cube material friction multiplier k",ylabel=UNITS[j],xticks=KS)
    arm_legend(fig)
    fig.text(.075,.028,"Lines show three-seed means. Shaded bands show ±1 sample SD across training seeds.",fontsize=8.5)
    return export(fig,out,"heldout_friction_response")


def contrasts(out,summary):
    fig,axs=new_fig(3,"Paired differences across the five friction levels",
        "Each seed contributes one equal-weight five-condition difference. M − B is the main method comparison.",4.75)
    for j,(ax,m) in enumerate(zip(axs,METRICS)):
        ax.axhline(0,color="#77818b",lw=.9)
        factor=100 if j<2 else 1
        for x,label in enumerate(PAIRS):
            effect=summary["contrasts"][label][m]
            dev=summary["development"]["contrasts"][label][m]
            ax.scatter(x-.21,factor*dev["mean"],marker="D",s=35,facecolors="white",edgecolors="#34383D",zorder=5)
            for s,marker in enumerate(("o","s","^")):
                ax.scatter(x+[-.105,-.01,.09][s],effect["per_seed"][str(s)]*factor,
                           c=SEED_COLORS[s],marker=marker,s=30,zorder=5)
            ax.errorbar(x+.20,factor*effect["mean"],yerr=factor*effect["sample_sd"],color="#202429",
                        marker="D",ms=4.6,capsize=3,lw=1.2,zorder=4)
        ax.set(title=TITLES[j],xticks=range(3),xticklabels=["M − B","A − M","A − B"],xlim=(-.45,2.45))
        ax.set_ylabel("Difference (percentage points)" if j<2 else "Difference in episode return")
    handles=[Line2D([],[],marker=m,linestyle="none",color=c,label=f"Seed {s}")
             for s,(c,m) in enumerate(zip(SEED_COLORS,("o","s","^")))]
    handles += [Line2D([],[],marker="D",linestyle="none",color="#202429",label="Held-out mean ± SD"),
                Line2D([],[],marker="D",linestyle="none",mfc="white",mec="#34383D",label="Development mean")]
    fig.legend(handles=handles,loc="lower left",bbox_to_anchor=(.065,.08),ncol=5,fontsize=8.4,
               frameon=False,columnspacing=1.6)
    fig.text(.075,.028,"Filled diamonds use held-out scenes (bank 40000). Open diamonds use development scenes (bank 20000).",fontsize=8.5)
    return export(fig,out,"heldout_paired_contrasts")


def post_arrival(out,rows,scope):
    n=scope["cohort_included"]
    fig,axs=new_fig(2,"Motion after first success",
        f"Exploratory matched cohort   ·   {n:,} of 1,500 scene / seed / friction combinations",4.9)
    fig.subplots_adjust(left=.09,right=.979,wspace=.35)
    steps=np.arange(scope["window"]+1)
    for ax,key,scale,title,unit in zip(axs,("mean_xy_distance_m","fraction_success"),(100,100),
            ("Distance from target center","Official success"),("Mean XY distance (cm)","Currently successful (%)")):
        for arm in ARMS:
            per_seed=[]
            for s in range(3):
                values=[]
                for t in steps:
                    bins=[r[key] for r in rows if r["arm"]==arm and r["training_seed"]==s and r["lag"]==t]
                    assert len(bins)==5
                    values.append(np.nan if any(v is None for v in bins) else statistics.mean(bins)*scale)
                per_seed.append(values)
            avg=np.mean(per_seed,axis=0);sd=np.std(per_seed,axis=0,ddof=1)
            ax.fill_between(steps,avg-sd,avg+sd,color=COLORS[arm],alpha=.10,linewidth=0)
            ax.plot(steps,avg,color=COLORS[arm],linestyle=STYLES[arm],marker=MARKERS[arm],markevery=4,
                    lw=1.9,ms=4.5)
        ax.set(title=title,xlabel="Steps after first success",ylabel=unit,xlim=(0,scope["window"]))
        if key=="mean_xy_distance_m":
            ax.axhline(10,color="#69747D",linestyle=":",lw=1.1)
            ax.text(.98,10,"  XY boundary (10 cm) ",transform=ax.get_yaxis_transform(),
                    va="bottom",ha="right",fontsize=8,backgroundcolor="white")
        else:
            low,high=ax.get_ylim()
            ax.set_ylim(min(0,low),max(102,high))
    arm_legend(fig)
    fig.text(.09,.033,"All three arms reached by step 30. The same episodes contribute at every lag. Bands show ±1 seed SD.",fontsize=8.2)
    return export(fig,out,"post_success_distance")


def draw_figures(out,condition,summary,tracks):
    with mpl.rc_context({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":11,
                         "axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":8,
                         "pdf.fonttype":42,"ps.fonttype":42,"savefig.transparent":False}):
        checks=[responses(out,condition),contrasts(out,summary),post_arrival(out,tracks,summary["exploratory_post_arrival"])]
    (out/"figure_export_checks.json").write_text(json.dumps({"figures":checks},indent=2)+"\n")
