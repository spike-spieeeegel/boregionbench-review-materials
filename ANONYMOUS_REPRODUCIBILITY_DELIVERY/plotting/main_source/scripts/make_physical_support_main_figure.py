#!/usr/bin/env python3
"""Draw the two-panel physical result figure from saved cell metrics."""
from __future__ import annotations
import argparse,csv,json,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    point=read(a.data/'physical_support_point_summary.csv');rows=read(a.data/'physical_support_interval_bycell.csv');summary=read(a.data/'physical_support_interval_equalcell_summary.csv')
    assert len(point)==8 and len(rows)==32 and len(summary)==4
    for r in point:
        r['api_group'],r['temperature_group']=r['cell_label'].split('/')
    by={(r['rule'],r['cell_label']):r for r in rows};sm={r['rule']:r for r in summary}
    for r in point:
        g=by[('Global spread/OOD',r['cell_label'])];j=by[('Joint shrinkage',r['cell_label'])]
        assert (float(g['coverage']),float(g['mean_width']))==(float(j['coverage']),float(j['mean_width']))
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':8.2,'axes.linewidth':.8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','legend.frameon':False})
    fig=plt.figure(figsize=(8.0,4.15))
    # Fixed, inspected scientific layout; the wider right panel keeps callouts legible.
    ax=fig.add_axes([.06,.255,.285,.61]);cax=fig.add_axes([.361,.255,.015,.61]);bx=fig.add_axes([.565,.255,.415,.61])
    api=['Heavy','Medium','Light'];temp=['Cool','Warm','Hot'];heat=np.full((3,3),np.nan);ns={}
    for r in point:
        i,j=api.index(r['api_group']),temp.index(r['temperature_group']);heat[i,j]=float(r['point_mae']);ns[(i,j)]=int(r['n_test'])
    cmap=mpl.colormaps['YlGnBu'].copy();cmap.set_bad('#eeeeee')
    im=ax.imshow(np.ma.masked_invalid(heat),cmap=cmap,vmin=.010,vmax=.065,aspect='equal')
    cb=fig.colorbar(im,cax=cax);cb.set_label('Held-out MAE (rb/STB)',fontsize=8)
    ax.set_xticks(range(3),temp);ax.set_yticks(range(3),api);ax.tick_params(length=0)
    ax.set_xlabel('Temperature group');ax.set_ylabel('API group')
    ax.set_xticks(np.arange(-.5,3,1),minor=True);ax.set_yticks(np.arange(-.5,3,1),minor=True);ax.grid(which='minor',color='white',linewidth=.8);ax.tick_params(which='minor',length=0)
    for i in range(3):
        for j in range(3):
            if np.isnan(heat[i,j]):
                # Bound each diagonal to the excluded cell and keep its label area clear.
                for intercept in np.arange(0,2.01,.18):
                    x0,x1=max(0,intercept-1),min(1,intercept)
                    start=np.array([j-.5+x0,i-.5+intercept-x0])
                    end=np.array([j-.5+x1,i-.5+intercept-x1]);vector=end-start
                    cuts=[0.,1.]
                    for dim,bounds in [(0,[j-.4,j+.4]),(1,[i-.22,i+.22])]:
                        if abs(vector[dim])>1e-12:
                            cuts += [(bound-start[dim])/vector[dim] for bound in bounds if 0<(bound-start[dim])/vector[dim]<1]
                    cuts=sorted(cuts)
                    for left,right in zip(cuts[:-1],cuts[1:]):
                        center=start+vector*((left+right)/2)
                        if j-.4<center[0]<j+.4 and i-.22<center[1]<i+.22:continue
                        segment=np.array([start+vector*left,start+vector*right])
                        ax.plot(segment[:,0],segment[:,1],color='#999999',lw=.7)
                ax.text(j,i,'Excluded\n(n=1)',ha='center',va='center',color='#555555',fontsize=8)
            else:ax.text(j,i,f'{heat[i,j]:.3f}\n(n={ns[i,j]})',ha='center',va='center',fontsize=8.1,color='white' if heat[i,j]>.045 else 'black')
    ax.set_title('Held-out point error by physical cell',pad=11,fontsize=8.5)
    ax.text(-.19,1.09,'(a)',transform=ax.transAxes,fontsize=10,fontweight='bold')
    colors={'Global spread/OOD':'#4c78a8','API shrinkage':'#f58518','Temperature shrinkage':'#54a24b'}
    markers={'Global spread/OOD':'o','API shrinkage':'s','Temperature shrinkage':'^'}
    display={'Global spread/OOD':'Global / Joint','API shrinkage':'API shrinkage','Temperature shrinkage':'Temperature shrinkage'}
    means={'Global spread/OOD':(.269,1.023),'API shrinkage':(.269,.975),'Temperature shrinkage':(.269,.825)}
    worst_text={'Global spread/OOD':(.212,.775),'API shrinkage':(.212,.684),'Temperature shrinkage':(.212,.575)}
    plotted=[]
    for rule in colors:
        rr=[r for r in rows if r['rule']==rule];x=np.array([float(r['mean_width']) for r in rr]);y=np.array([float(r['coverage']) for r in rr])
        bx.scatter(x,y,s=20,color=colors[rule],marker=markers[rule],alpha=.50,edgecolors='none',zorder=2)
        mx,my=float(sm[rule]['mean_cell_width']),float(sm[rule]['mean_cell_coverage'])
        bx.scatter([mx],[my],s=72,color=colors[rule],marker=markers[rule],edgecolors='black',linewidths=.7,zorder=6)
        bx.annotate(f'Mean {my:.3f} / {mx:.3f}',(mx,my),xytext=means[rule],fontsize=8,color=colors[rule],ha='left',va='center',arrowprops={'arrowstyle':'-','color':colors[rule],'lw':.6,'relpos':(0,.5)},zorder=7)
        iy=int(np.argmin(y));cell=rr[iy]['cell_label'];wx,wy=float(x[iy]),float(y[iy])
        assert abs(wy-float(sm[rule]['worst_cell_coverage']))<1e-14
        bx.scatter([wx],[wy],s=84,facecolors='none',edgecolors='black',marker='o',linewidths=.95,zorder=5)
        bx.annotate(f'{cell}: {wy:.3f}',(wx,wy),xytext=worst_text[rule],ha='left',va='center',fontsize=8,color=colors[rule],arrowprops={'arrowstyle':'-','color':colors[rule],'lw':.65},zorder=7)
        plotted.append({'rule':rule,'mean_x':mx,'mean_y':my,'worst_cell':cell,'worst_point_x_cell_width':wx,'worst_point_y':wy})
    bx.axhline(.9,color='#555555',linestyle='--',lw=.8,zorder=1)
    bx.text(.463,.891,'Nominal 0.90',ha='right',va='top',fontsize=7.2,color='#444444')
    bx.set_xlim(.075,.47);bx.set_ylim(.56,1.055)
    bx.set_xlabel(r'Mean interval width within held-out cell, $B_o$ (rb/STB)',fontsize=8.5)
    bx.set_ylabel('Empirical coverage within held-out cell',fontsize=8)
    bx.set_title('Coverage–width behaviour by interval rule',pad=11,fontsize=8.5)
    bx.text(-.15,1.09,'(b)',transform=bx.transAxes,fontsize=10,fontweight='bold')
    bx.set_axisbelow(True);bx.grid(axis='y',color='#dddddd',lw=.5,alpha=.7)
    handles=[Line2D([0],[0],marker=markers[r],linestyle='none',color=colors[r],label=display[r],markersize=5) for r in colors]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.079),ncol=3,fontsize=8)
    fig.text(.5,.047,'Small markers: cells    |    Large filled markers: equal-cell means    |    Black rings: least-covered cells',ha='center',fontsize=7.5)
    # Match the square heatmap's final plot height; keep the wider comparison panel.
    fig.canvas.draw()
    box=ax.get_position()
    bx.set_position([.565,box.y0,.415,box.height])
    cax.set_position([.361,box.y0,.015,box.height])
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(fig,axes=[ax,bx],panel_ids=['a','b'],row_groups=[{'id':'physical-row','panels':['a','b']}],exemptions=[{'panels':['a','b'],'checks':['panel-width'],'reason':'Square support matrix and wider coverage-width scatter have distinct encodings.'}],json_out=a.out/'FIGURE5_ALIGNMENT.json',strict=True)
    target=a.out/'Figure5_ExactSeparated_PhysicalSupport'
    fig.savefig(target.with_suffix('.pdf'),bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(target.with_suffix('.svg'),bbox_inches='tight')
    fig.savefig(target.with_suffix('.png'),dpi=600,bbox_inches='tight');plt.close(fig)
    (a.out/'FIGURE5_COORDINATE_AUDIT.json').write_text(json.dumps({'model_refits':0,'no_jitter':True,'global_joint_overlap':True,'mean_label_order':'coverage / width','worst_x_coordinate':'width of the least-covered cell, NOT the equal-cell mean width','points':plotted,'inputs':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.data.glob('physical_support_*.csv')}},indent=2),encoding='utf8')
    print('Figure 5 exported from protocol-matched cell metrics.')
if __name__=='__main__':main()
