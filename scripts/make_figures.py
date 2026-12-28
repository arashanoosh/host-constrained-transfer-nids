"""Figures for the revised paper. All numbers come from the ten-seed results report (mean, SD over seeds 42-51)."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy import stats
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','Times New Roman'],'font.size':10,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#666666','axes.labelcolor':'#191919',
 'xtick.color':'#666666','ytick.color':'#666666','mathtext.fontset':'stix'})
BLUE,ORANGE,TXT,SEC='#257de0','#f47230','#191919','#666666'
T=stats.t.ppf(0.975,9)/np.sqrt(10)   # 95% CI half-width factor for n=10 seeds

# ---------- Figure 2: conditional transfer vs budget ----------
eps=[0.2,0.5,1.0,2.0]
k1=np.array([66.1,63.4,63.6,62.8]); k1s=np.array([8.5,6.4,3.4,4.1])
k2=np.array([6.5,7.4,8.7,12.7]);   k2s=np.array([3.7,3.4,2.8,3.6])
fig,ax=plt.subplots(figsize=(6.2,3.6))
x=np.arange(4)
for m,s,c,lab,off in [(k1,k1s,BLUE,'Within dataset (K1)',-0.04),(k2,k2s,ORANGE,'Across datasets (K2)',0.04)]:
    lo=np.clip(m-T*s,0,None); hi=m+T*s
    ax.errorbar(x+off,m,yerr=[m-lo,hi-m],color=c,lw=2,marker='o',ms=7,capsize=4,elinewidth=1.2,
                markeredgecolor='white',markeredgewidth=1.5)
    ax.text(3.12,m[-1],lab,color=TXT,va='center',fontsize=9.5)
ax.set_xticks(x); ax.set_xticklabels([f'ε = {e}' for e in eps])
ax.set_ylabel('Conditional transfer (%)'); ax.set_ylim(0,100); ax.set_xlim(-0.3,4.3)
ax.yaxis.grid(True,color='#e6e6e6',lw=0.8); ax.set_axisbelow(True)
ax.set_xlabel('Host-action budget')
fig.tight_layout(); fig.savefig('fig2_conditional_transfer.png',dpi=220); plt.close(fig)

# ---------- Figure 3: per-pair K1 vs K2 at eps=1.0 ----------
pairs=['MLP → XGBoost','MLP → RF','MLP → 1D-CNN','1D-CNN → XGBoost','1D-CNN → RF','1D-CNN → MLP',
       'Ensemble → XGBoost','Ensemble → RF','Ensemble → MLP','Ensemble → 1D-CNN']
K1=[(23.7,10.2),(86.3,7.8),(23.7,8.8),(28.2,16.0),(77.4,10.2),(61.9,12.3),(31.6,11.7),(90.7,6.4),(93.9,5.3),(63.6,19.1)]
K2=[(7.0,5.9),(20.3,10.1),(7.3,6.5),(5.0,4.9),(14.5,10.4),(4.5,5.4),(4.7,5.6),(18.0,11.4),(7.1,6.9),(4.4,3.0)]
fig,ax=plt.subplots(figsize=(6.4,4.6)); y=np.arange(len(pairs))[::-1]; h=0.36
for vals,c,off,lab in [(K1,BLUE,h/2,'Within dataset (K1)'),(K2,ORANGE,-h/2,'Across datasets (K2)')]:
    m=np.array([v[0] for v in vals]); s=np.array([v[1] for v in vals])
    ax.barh(y+off,m,height=h-0.04,color=c,label=lab,edgecolor='white',linewidth=1)
    ax.errorbar(m,y+off,xerr=s,fmt='none',ecolor='#444444',elinewidth=0.9,capsize=2)
ax.set_yticks(y); ax.set_yticklabels(pairs); ax.set_xlim(0,105)
ax.set_xlabel('Conditional transfer at ε = 1.0 (%); error bars: ±1 SD over 10 seeds')
ax.xaxis.grid(True,color='#e6e6e6',lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False,loc='upper right',fontsize=9)
fig.tight_layout(); fig.savefig('fig3_pairwise_k1_k2.png',dpi=220); plt.close(fig)

# ---------- Figure 1: experimental pipeline ----------
fig,ax=plt.subplots(figsize=(7.4,4.0)); ax.set_xlim(0,100); ax.set_ylim(0,60); ax.axis('off')
def box(x,y,w,h,title,body,fc='#f4f7fb',ec='#9fb7d6'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1.0',fc=fc,ec=ec,lw=1.1))
    ax.text(x+w/2,y+h-1.8,title,ha='center',va='top',fontsize=8.2,weight='bold',color=TXT)
    ax.text(x+w/2,y+h-5.6,body,ha='center',va='top',fontsize=7.1,color=SEC,linespacing=1.35)
def arrow(x1,y1,x2,y2,lab=None,dy=1.1):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',color='#555555',lw=1.0,shrinkA=0,shrinkB=0))
    if lab: ax.text((x1+x2)/2,(y1+y2)/2+dy,lab,ha='center',va='bottom',fontsize=6.9,color=SEC)
box(1,4,16,52,"Datasets","NetFlow v2:\nUNSW-NB15\nCIC-IDS2018\nToN-IoT\n\n38 features\n\nresampled and\nsplit 60/20/20\nper seed\n(42–51)")
box(24,42,20,14,"Surrogate $s$","MLP, 1D-CNN or\nensemble; trained on $D_a$")
box(24,23,20,14,"Attack flows","≤120 test flows of $D_b$;\nkept if in $A_t \\cap A_s$",fc='#fdf3ee',ec='#e8b39a')
box(24,4,20,14,"Target $t$","XGBoost, RF, MLP,\n1D-CNN; trained on $D_b$")
box(51,42,20,14,"Action-space CPGD","$\\Delta b$, $\\Delta p_k$, $\\Delta t$ within $\\mathcal{A}(x)$;\nprojection, rounding",fc='#fdf3ee',ec='#e8b39a')
box(51,23,20,14,"Reconstruction $\\Phi$","$x' = \\Phi(x, a)$: client-side\nfeatures recomputed")
box(78,4,21,52,"Metrics","coverage\n$|A_t \\cap A_s| \\, / \\, |A_t|$\n\nsurrogate success\n$f_s(x') =$ benign\n\nP2 evasion\n$f_s(x') = f_t(x') =$ benign\n\nconditional transfer\nP2 / surrogate success\n\nK1: $D_a = D_b$\nK2: $D_a \\neq D_b$",fc='#eef6f1',ec='#94c7a7')
arrow(17.3,49,23.7,49,'train'); arrow(17.3,30,23.7,30,'test'); arrow(17.3,11,23.7,11,'train')
arrow(44.3,49,50.7,49,'gradients'); arrow(44.3,32,50.7,44,'$x$',dy=0.3)
arrow(61,41.7,61,37.3,None); ax.text(62.2,38.9,'$a$',fontsize=7.5,color=SEC)
arrow(71.3,49,77.7,49,'$f_s(x\')$'); arrow(71.3,30,77.7,30,'$x\'$'); arrow(44.3,11,77.7,11,'$f_t(x\')$')
fig.savefig('fig1_pipeline.png',dpi=220,bbox_inches='tight'); plt.close(fig)
print('ok')
