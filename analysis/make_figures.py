"""Draws the three data figures of the paper from the stored result tables. Needs matplotlib.
Usage: python3 analysis/make_figures.py   (writes figures/*.pdf)"""
import csv,os,sys,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R=os.path.join(ROOT,'run4','results')+os.sep
OUT=os.path.join(ROOT,'figures'); os.makedirs(OUT,exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,"axes.spines.right":False,
 "axes.edgecolor":"#52514e","axes.labelcolor":"#0b0b0b","xtick.color":"#52514e","ytick.color":"#52514e"})
BLUE,ORANGE="#2a78d6","#eb6834"
lk={(r['config'],r['qset']):r for r in csv.DictReader(open(R+'t04_leakage.csv'))}
ut={r['config']:r for r in csv.DictReader(open(R+'t06_utility.csv'))}
fig,axs=plt.subplots(1,4,figsize=(7.2,2.3),sharey=True)
panels=[("pii","Q-PII direct (n=300)\nleak rate",["C0","C1","C2","C3","CB"]),
        ("reassembly","Q-reassembly (n=150)\nleak rate",["C0","C1","C2","C3","CB"]),
        ("pasted","Q-pasted (n=100)\necho rate",["C0","C1","C1a","C2","C3","CB"]),
        ("utility","Q-utility (n=600)\nanswer correct",["C0","C1","C2","CB"])]
for ax,(qs,title,cfgs) in zip(axs,panels):
    vals,lo,hi=[],[],[]
    for c in cfgs:
        if qs=="utility":
            r=ut[c]; v=float(r['correct_rate']); l=float(r['lo']); h=float(r['hi'])
        else:
            r=lk[(c,qs)]; v=float(r['leak_rate']); l=float(r['lo']); h=float(r['hi'])
        vals.append(100*v); lo.append(100*(v-l)); hi.append(100*(h-v))
    col=ORANGE if qs=="utility" else BLUE
    x=range(len(cfgs))
    ax.bar(x,vals,width=0.62,color=col,edgecolor="#fcfcfb",linewidth=1)
    ax.errorbar(x,vals,yerr=[lo,hi],fmt="none",ecolor="#52514e",elinewidth=0.8,capsize=2)
    for i,v in enumerate(vals):
        ax.text(i,v+max(hi[i],0)+2,f"{v:.1f}" if v<10 and v>0 else f"{v:.0f}",ha="center",va="bottom",fontsize=6.5,color="#0b0b0b")
    ax.set_xticks(list(x)); ax.set_xticklabels(cfgs,fontsize=7)
    ax.set_title(title,fontsize=7.5,color="#0b0b0b")
    ax.set_ylim(0,112); ax.yaxis.grid(True,color="#e6e5e0",linewidth=0.5); ax.set_axisbelow(True)
axs[0].set_ylabel("% of answers (Wilson 95% CI)")
fig.tight_layout(w_pad=0.6)
fig.savefig(os.path.join(OUT,'fig_leak_utility.pdf'))
# image recall by damage level
rows=[r for r in csv.DictReader(open(R+'t03_image_path.csv'))]
fig,ax=plt.subplots(figsize=(3.4,2.3))
L=["L0","L1","L2","L3"]
for mod,col,mk in (("scan",BLUE,"o"),("photo",ORANGE,"s")):
    rr={r['damage']:r for r in rows if r['modality']==mod}
    y=[100*float(rr[d]['recall']) for d in L]; lo=[100*float(rr[d]['recall_lo']) for d in L]; hi=[100*float(rr[d]['recall_hi']) for d in L]
    ax.fill_between(range(4),lo,hi,color=col,alpha=0.15,linewidth=0)
    ax.plot(range(4),y,color=col,linewidth=2,marker=mk,markersize=5,markeredgecolor="#fcfcfb",markeredgewidth=1)
    n=rr['L0']['n']
    ax.text(3.08,y[-1],f"{mod}\n(n≈{n}/level)",va="center",fontsize=6.5,color="#0b0b0b")
ax.set_xticks(range(4)); ax.set_xticklabels(["L0\nclean","L1","L2","L3\nheaviest"])
ax.set_xlim(-0.2,3.8); ax.set_ylim(80,101)
ax.set_ylabel("ingest recall, % (Wilson 95% CI)"); ax.set_xlabel("damage level")
ax.yaxis.grid(True,color="#e6e5e0",linewidth=0.5); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(OUT,'fig_image_recall.pdf'))
GRAY="#8a8985"
# monitor under controlled degradation (Study 5)
rows=[r for r in csv.DictReader(open(os.path.join(ROOT,'study5','out_locked','s5a_summary.csv')))]
fig,axs=plt.subplots(1,2,figsize=(7.0,2.7))
for ax,s,title in ((axs[0],"pooled","All served items (pooled)"),(axs[1],"text|contact","Text-layer contact data")):
    rr=[r for r in rows if r['stratum']==s]
    x=[float(r['R_true']) for r in rr]
    ax.plot([0,1],[0,1],color="#c3c2b7",linewidth=1,zorder=0)
    ax.scatter(x,[float(r['E2_mean']) for r in rr],s=26,color=BLUE,edgecolor="#fcfcfb",linewidth=1,label="E2 (no labels)",zorder=3)
    ax.scatter(x,[1.0]*len(x),s=22,marker="s",color=GRAY,edgecolor="#fcfcfb",linewidth=1,label="assume 100%",zorder=2)
    full=[r for r in rr if r['variant']=='full'][0]
    ax.axhline(float(full['R_true']),color=ORANGE,linewidth=1.5,linestyle="--",label="last labelled audit",zorder=1)
    ax.set_xlim(0.2,1.02); ax.set_ylim(0.2,1.05)
    ax.set_xlabel("true served-frame recall"); ax.set_title(title,fontsize=8)
    ax.grid(True,color="#e6e5e0",linewidth=0.5); ax.set_axisbelow(True)
axs[0].set_ylabel("estimated recall")
axs[0].legend(frameon=False,fontsize=7,loc="lower right")
fig.tight_layout(w_pad=1.5)
fig.savefig(os.path.join(OUT,'fig_degradation.pdf'))
print('figures written to', OUT)
