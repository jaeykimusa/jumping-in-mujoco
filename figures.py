"""Create figures from the saved state and torque logs."""
from pathlib import Path
import json
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from replay import scene_model
import mujoco

ROOT=Path(__file__).resolve().parent
D,F=ROOT/'data',ROOT/'figs'
F.mkdir(exist_ok=True)
teal,rus,ink,muted,sky='#087d79','#b85924','#193746','#526974','#cce7e5'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':ink,'text.color':ink,'axes.titlecolor':ink,'xtick.color':muted,'ytick.color':muted,'axes.edgecolor':'#8a9da5','legend.frameon':False,'axes.titleweight':'bold','axes.titlesize':10,'axes.axisbelow':True,'lines.linewidth':1.6,'savefig.facecolor':'white','font.family':'DejaVu Sans'})
def save(fig,name):
    fig.savefig(F/(name+'.png'),dpi=225,bbox_inches='tight',pad_inches=.07)
    plt.close(fig)
def label(ax,title): ax.set_title(title,loc='left',pad=5)
def grid(ax): ax.grid(axis='y',lw=.55,color='#d9e3e5')
def load(k): return np.load(D/(k+'.npz'))
def architecture():
    fig,ax=plt.subplots(figsize=(8.55,3.48));ax.set_xlim(0,12.6);ax.set_ylim(0,5);ax.axis('off')
    def line(points,c=ink,head=True):
        x,y=zip(*points); ax.plot(x,y,color=c,lw=1.35,solid_joinstyle='round')
        if head:
            p,q=points[-2:]; delta=np.subtract(q,p); orig=np.array(q)-.08*delta/np.linalg.norm(delta)
            ax.annotate('',q,orig,arrowprops=dict(arrowstyle='-|>',color=c,lw=1.25,mutation_scale=11,shrinkA=0,shrinkB=0))
    def box(x,y,w,h,txt,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.03,rounding_size=0.06',facecolor=color,edgecolor=ink,lw=1.05))
        ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=9.1)
    def summ(x,y):
        ax.add_patch(Circle((x,y),.20,edgecolor=ink,facecolor='white',linewidth=1.1));ax.text(x,y,'Σ',ha='center',va='center',fontsize=10)
    box(.05,1.48,1.65,2.65,'Offline jump\noptimizer','#edf2f3')
    for y,name in [(3,r'$q_r$'),(1.8,r'$\dot q_r$')]:
        line([(1.7,y),(3.,y)]); ax.text(2.04,y+.13,name)
    summ(3.2,3.0);summ(3.2,1.8)
    box(4,2.68,1.25,.64,'P   $K_p$','#dcf0ed');box(4,1.48,1.25,.64,'D   $K_d$','#dcf0ed')
    for y in [3,1.8]:
        line([(3.4,y),(3.97,y)]);ax.text(2.90,y+.11,'+',fontsize=9)
    line([(5.28,3),(6.55,3),(6.55,2.6)]);line([(5.28,1.8),(6.55,1.8),(6.55,2.2)])
    summ(6.55,2.4)
    line([(1.7,3.8),(1.96,3.8),(1.96,4.52),(7.0,4.52),(7.0,2.69),(6.70,2.54)])
    ax.text(3.05,4.63,r'$\tau_{ff}$   reference torque',fontsize=9)
    line([(6.75,2.4),(7.62,2.4)]);box(7.65,2.06,1.15,.68,'Motor\nlimits','#f5efe3');line([(8.83,2.4),(9.63,2.4)])
    box(9.66,1.85,2.05,1.1,'Go2 robot\n+ contact','#e6edf2')
    line([(11.74,2.4),(12.2,2.4),(12.2,.43),(3.2,.43),(3.2,1.6)],teal)
    line([(11.93,2.4),(11.93,.97),(2.66,.97),(2.66,2.57),(3.2,2.57),(3.2,2.80)],teal)
    ax.text(5.77,1.05,r'Measured angle  $q_m$',color=teal,fontsize=9);ax.text(5.77,.04,r'Measured rate  $\dot q_m$',color=teal,fontsize=9)
    ax.text(3.31,2.59,'−',fontsize=10);ax.text(3.31,1.43,'−',fontsize=10)
    ax.text(9.2,2.57,r'$\tau$',fontsize=10)
    ax.scatter([11.93],[2.4],s=9,color=teal,zorder=4)
    ax.set_aspect('equal')
    save(fig,'architecture')
def mechanism():
    model=scene_model(ROOT/'model/scene.xml');data=mujoco.MjData(model);data.qpos[:]=load('pd')['qpos_mj'][0];mujoco.mj_forward(model,data)
    fig,ax=plt.subplots(figsize=(7.5,2.58));ax.set_aspect('equal')
    hip,thigh,calf,feet={},{},{},{}
    for leg in ['RL','FL']:
        for out,j in [(hip,'hip'),(thigh,'thigh'),(calf,'calf')]: out[leg]=data.xanchor[model.joint(leg+'_'+j+'_joint').id][[0,2]]
        feet[leg]=data.geom_xpos[model.geom(leg).id][[0,2]]
    ax.add_patch(Rectangle((-.19,data.qpos[2]-.045),.38,.09,fc='#e2e9ed',ec=ink,lw=1.7))
    for leg in ['RL','FL']:
        points=np.vstack([thigh[leg],calf[leg],feet[leg]])
        ax.plot(*points.T,color=ink,lw=4,solid_capstyle='round');ax.scatter(*points[:2].T,s=53,facecolor='white',edgecolor=teal,lw=1.8,zorder=4)
        ax.add_patch(Circle(feet[leg],.022,fc=sky,ec=teal,lw=1.6))
    ax.plot([-.36,.52],[0,0],color=muted,lw=1)
    ax.annotate('Trunk and hip axis',xy=(.19,.288),xytext=(.32,.35),arrowprops={'arrowstyle':'-','color':muted},fontsize=9)
    ax.annotate('Knee hinge',xy=calf['FL'],xytext=(.31,.215),arrowprops={'arrowstyle':'-','color':muted},fontsize=9)
    ax.annotate('22 mm radius',xy=feet['FL'],xytext=(.32,.084),arrowprops={'arrowstyle':'-','color':muted},fontsize=9)
    ax.set(xlim=(-.39,.57),ylim=(-.009,.39),xlabel='Forward position, x (m)',ylabel='Height, z (m)');grid(ax)
    save(fig,'mechanism')
def plan():
    s=load('reference_045'); fig,(a,b)=plt.subplots(2,1,figsize=(7.3,2.72),sharex=True,gridspec_kw={'height_ratios':[1.35,1]},layout='constrained')
    t=s['t']; a.plot(t,s['q'][0],color=teal,label='Forward position');a.plot(t,s['q'][2],color=rus,label='Base height'); a.set_ylabel('Position (m)');grid(a);a.legend(loc='upper left',ncol=2,fontsize=8)
    for y,lift in [(1,.44),(0,.54)]:
        for start,end in [(0,lift),(.78,1.22)]: b.barh(y,end-start,left=start,height=.42,color=teal)
    b.set_yticks([0,1],['Rear pair','Front pair']); b.set_ylim(-.5,1.5);b.set_xlim(0,1.22);b.set_xlabel('Reference time (s)'); b.set_xticks([0,.2,.44,.54,.78,1,1.22])
    for ax in [a,b]:
        ax.axvspan(.54,.78,color=sky,alpha=.50,zorder=0)
        for t in [.44,.54,.78]: ax.axvline(t,color=muted,lw=.7,ls=':')
    save(fig,'plan')
def linear():
    j=json.loads((D/'linear.json').read_text())
    fig,(a,b)=plt.subplots(1,2,figsize=(7.9,2.95),layout='constrained')
    re=np.linspace(-134,-20,300); slope=np.sqrt(1-.59116**2)/.59116
    a.fill_between(re,np.maximum(-52,slope*re),np.minimum(52,-slope*re),color='#e7f3ef',zorder=0)
    a.axvline(-20,color=teal,lw=1,ls='--');xx=np.linspace(-39,0,120); a.plot(xx,slope*xx,color=teal,lw=.8,ls=':');a.plot(xx,-slope*xx,color=teal,lw=.8,ls=':');a.axhline(0,color='#9aa9ad',lw=.7)
    tt=np.linspace(0,.45,1600)
    colors=[rus,teal,'#5f6595'];marks=['^','x','s']
    for kd,col,mark in zip([1,2,4],colors,marks):
        poles=np.array(j['cases'][str(kd)]['poles']);a.scatter(*poles.T,s=40,marker=mark,color=col,zorder=5,label=f'$K_d$ = {kd}')
        _,y=signal.step(([40],[j['J'],kd+j['b'],40]),T=tt);b.plot(tt,y*.05,color=col,label=f'$K_d$ = {kd}')
    a.set(xlabel='Real part (1/s)',ylabel='Imaginary part (rad/s)',xlim=(-134,3),ylim=(-52,52))
    a.legend(loc='upper left',fontsize=7,ncol=1);label(a,'A   Closed-loop poles')
    b.axhspan(.049,.051,color='#cce7e0',zorder=0);b.axhline(.05,ls='--',color=ink,lw=.8);b.set(xlabel='Time (s)',ylabel='Angle change (rad)',xlim=(0,.45),ylim=(0,.062));label(b,'B   Position step, 0.05 rad');grid(b)
    save(fig,'linear')
def traces():
    p=load('pd');o=load('open'); t=p['t'];tu=p['t_u']; j=1
    fig,axs=plt.subplots(2,2,figsize=(7.7,3.48),sharex=True,layout='constrained')
    sig=[(t,p['q_ref'][:,0],o['qpos_mj'][:,0],p['qpos_mj'][:,0],'A   Forward position (m)'),
         (t,p['q_ref'][:,j+6],o['qpos_mj'][:,j+7],p['qpos_mj'][:,j+7],'B   Front-left thigh angle (rad)'),
         (t,p['dq_ref'][:,j+6],o['qvel_mj'][:,j+6],p['qvel_mj'][:,j+6],'C   Front-left thigh rate (rad/s)'),
         (tu,p['u_ff'][:,j],o['u_sim'][:,j],p['u_sim'][:,j],'D   Front-left thigh torque (N·m)')]
    for ax,(tx,r,op,cl,title) in zip(axs.flat,sig):
        ax.axvspan(.54,.78,color='#dceeed',alpha=.80)
        ax.axvline(1.22,color=muted,ls=':',lw=.8)
        ax.plot(tx,op,color=rus,lw=1.3,label='Feedforward only')
        ax.plot(tx,cl,color=teal,lw=1.5,label='Feedforward + PD')
        ax.plot(tx,r,color=ink,ls=(0,(3,2)),lw=1.05,label='Reference')
        label(ax,title);grid(ax);ax.set_xlim(0,1.62);ax.set_xticks([0,.4,.8,1.2,1.6]);ax.yaxis.set_major_locator(MaxNLocator(4))
    for ax in axs[1]:ax.set_xlabel('Time (s)')
    h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,ncol=3,loc='outside upper center',fontsize=8)
    save(fig,'traces')
def disturbance():
    base=load('pd'); t=base['t']
    fig,ax=plt.subplots(figsize=(7.2,1.50),layout='constrained')
    for k,c,ls,txt in [('noise',teal,'-','Noise only'),('pulse',rus,'-','Rearward pulse'),('both',ink,'--','Pulse + noise')]:
        r=load(k); delta=100*(r['qpos_mj'][:,0]-base['qpos_mj'][:,0]);ax.plot(t,delta,c=c,ls=ls,lw=1.35,label=txt)
    ax.axvspan(.620,.670,color='#e9dbca',alpha=.85);ax.axvline(.789,c=muted,ls=':',lw=1);ax.set(xlim=(.5,1.62),xlabel='Time (s)',ylabel='Δ base x (cm)')
    ax.set_xticks([.5,.62,.79,1.,1.22,1.4,1.62]);ax.set_yticks([-1.,-.5,0]);grid(ax);ax.legend(loc='lower center',bbox_to_anchor=(.5,1.0),ncol=3,fontsize=7.7)
    save(fig,'disturbance')
if __name__=='__main__':
    architecture();mechanism();plan();linear();traces();disturbance()
