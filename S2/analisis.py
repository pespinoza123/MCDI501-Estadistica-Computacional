# %% md
# Sumativa 2 · Informe 3: validación de resultados de riesgo crediticio
# **Pamela Espinoza Díaz, grupo 9 · MCDI501 · UNAB**
#
# Se valida la S1 corregida sin modificar su base fija. Los resultados calculados aquí no son predicciones para una cartera real. Cada etapa exporta sus resultados a CSV y, cuando corresponde, una figura. Semilla raíz: 42; flujos independientes por etapa. Los IC y las pruebas usan nivel nominal de 95% y 5%.
# %%
from pathlib import Path
import hashlib, json, time, sys
import numpy as np
import pandas as pd
from scipy import stats as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import display, Image

root = Path.cwd()
if not (root/'S1').is_dir():
    root = root.parent
assert (root/'S1').is_dir(), 'Ejecutar con el ZIP extraído y S1 y S2 en la misma carpeta.'
out = root/'S2'/'resultados'
fig = root/'S2'/'figuras'
synt = root/'S2'/'datos_sinteticos'
for p in (out,fig,synt):
    p.mkdir(exist_ok=True)
f = root/'S1/datos/datos_procesados.csv'
sha = hashlib.sha256(f.read_bytes()).hexdigest()
assert sha=='6875521acbf5b44ee9f2c2164a123239a18a9d3d309370e785fbff897ec30296'
df = pd.read_csv(f)
assert len(df)==30000 and df.ID.is_unique and df.DEFAULT.isin([0,1]).all()
assert df.DEFAULT.sum()==6636 and (df[['LIMIT_BAL','BILL_AMT1']].isna().sum()==3600).all()
s1 = root/'S1/resultados'
old_ci = pd.read_csv(s1/'intervalos.csv').set_index('variable')
old_tests = pd.read_csv(s1/'pruebas.csv').set_index('variable')
old_rho = pd.read_csv(s1/'spearman.csv', index_col=0)
B, P, M = 20_000, 20_000, 100_000
streams = [np.random.default_rng(s) for s in np.random.SeedSequence(42).spawn(20)]
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':11,'axes.titleweight':'bold'})
blue, navy, red, gold = '#1876A8','#17334E','#A83D43','#A4640E'
def export(frame, name):
    frame.to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
    display(frame.round(6))
def save(name):
    plt.savefig(fig/(name+'.png'),dpi=180,bbox_inches='tight',facecolor='white')
    plt.close()
    display(Image(filename=str(fig/(name+'.png')),width=740))
y=df.DEFAULT.to_numpy()
p0=y.mean()
g=df.dropna(subset=['LIMIT_BAL'])
x1=g.loc[g.DEFAULT.eq(1),'LIMIT_BAL'].to_numpy()
x0=g.loc[g.DEFAULT.eq(0),'LIMIT_BAL'].to_numpy()
delta=x1.mean()-x0.mean()
print(f'Base: {len(df):,} filas; default={int(y.sum()):,}; límites útiles: {len(x1):,} y {len(x0):,}; SHA-256 {sha}')
# %% md
# 1. Bootstrap: cinco estimandos, con 20.000 remuestras cada uno
#
# Se reproducen los tres intervalos publicados en S1 (edad, límite general y primera factura) y se agregan los dos solicitados por el profesor: proporción y diferencia de medias del límite. Wilson y Welch son referencias clásicas nuevas para estos dos estimandos: S1 reportó la proporción y la prueba de Welch, no esos dos IC. IC percentil: cuantiles 2,5% y 97,5%; BCa: sesgo mediano con medio peso a empates y aceleración jackknife (Efron, 1987). Para las medias, se muestrea con reemplazo a tamaño original; simulamos conteos multinomiales sobre valores repetidos, exactamente equivalentes a remuestrear los registros. Para DEFAULT esos conteos se reducen a una binomial empírica. Para la diferencia se fijan los tamaños por grupo y se remuestrean por separado. Los IC no corrigen sesgo de selección si lo hubiera ni representan un 95% de probabilidad de que el parámetro esté en este intervalo particular.
# %%
def means_boot(x,rng):
    val,c=np.unique(x,return_counts=True)
    return np.concatenate([rng.multinomial(len(x),c/len(x),size=min(192,B-i))@val/len(x) for i in range(0,B,192)])
def acceleration(*contrib):
    u=np.concatenate(contrib)
    return np.sum(u**3)/(6*np.sum(u**2)**1.5)
def bca(arr,est,acc):
    tie=np.isclose(arr,est,rtol=0,atol=1e-12)
    rank=((arr[~tie]<est).sum()+.5*tie.sum())/len(arr)
    z0=st.norm.ppf(np.clip(rank,1/(2*len(arr)),1-1/(2*len(arr))))
    z=st.norm.ppf([.025,.975])
    adjusted=st.norm.cdf(z0+(z0+z)/(1-acc*(z0+z)))
    return np.quantile(arr,adjusted),z0,adjusted
def welch_interval(a,b):
    a2,b2=a.var(ddof=1)/len(a),b.var(ddof=1)/len(b)
    se=np.sqrt(a2+b2)
    dof=(a2+b2)**2/(a2*a2/(len(a)-1)+b2*b2/(len(b)-1))
    d=a.mean()-b.mean()
    return d+np.array([-1,1])*st.t.ppf(.975,dof)*se
def wilson(k,n):
    obj=st.binomtest(k,n).proportion_ci(.95,method='wilson')
    return obj.low,obj.high
boot_store={}; boot_rows=[]
def add_boot(key,draws,est,acc,n,clas,source,unit):
    perc=np.quantile(draws,[.025,.975])
    bc,z0,q=bca(draws,est,acc)
    boot_store[key]=draws
    boot_rows.append([key,n,unit,est,*clas,*perc,*bc,source,acc,z0,*q])
for i,key in enumerate(['AGE','LIMIT_BAL','BILL_AMT1']):
    x=df[key].dropna().to_numpy()
    s=old_ci.loc[key]
    old=s[['LI','LS']].to_numpy(float)
    classical=x.mean()+np.array([-1,1])*st.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    assert np.allclose(classical,old,rtol=3e-6)
    add_boot(key,means_boot(x,streams[i]),x.mean(),acceleration((x-x.mean())/len(x)),len(x),old,'S1: t de una media','años' if key=='AGE' else 'NT$')
add_boot('Tasa default',streams[3].binomial(len(y),p0,B)/len(y),p0,acceleration((y-p0)/len(y)),len(y),wilson(int(y.sum()),len(y)),'S2: Wilson complementario','proporción')
add_boot('Diferencia límite',means_boot(x1,streams[4])-means_boot(x0,streams[5]),delta,acceleration((x1-x1.mean())/len(x1),-(x0-x0.mean())/len(x0)),len(g),welch_interval(x1,x0),'S2: Welch complementario','NT$')
bo=pd.DataFrame(boot_rows,columns=['estimando','n','unidad','estimacion','clasico_li','clasico_ls','percentil_li','percentil_ls','bca_li','bca_ls','referencia','aceleracion','z0','cuantil_bca_li','cuantil_bca_ls'])
export(bo,'01_intervalos')
pd.DataFrame(boot_store).to_csv(out/'01_remuestras_bootstrap.csv.gz',index=False,compression={'method':'gzip','mtime':0})
fig1,ax1=plt.subplots(2,3,figsize=(12,5.2),layout='constrained')
short=['Edad','Límite medio','Primera factura','Tasa de incumplimiento','Diferencia de límite']
for j,(ax,(_,r)) in enumerate(zip(ax1.flat,bo.iterrows())):
    scale,unit=(100,'%') if j==3 else (1 if j==0 else .001,'años' if j==0 else 'miles de NT$')
    for i,(m,label,color) in enumerate(zip(['clasico','percentil','bca'],['Clásico','Percentil','BCa'],[navy,blue,red])):
        ax.hlines(i,r[m+'_li']*scale,r[m+'_ls']*scale,color=color,lw=3)
        ax.plot(r.estimacion*scale,i,marker='o',color=color,ms=4)
    ax.set(yticks=range(3),yticklabels=['Clásico','Percentil','BCa'],xlabel=unit,title=short[j]); ax.grid(axis='x',alpha=.22)
ax1.flat[-1].axis('off')
save('01_intervalos')
print('El solapamiento es descriptivo: no constituye una prueba de igualdad entre métodos. Los métodos comparten observaciones; no constituyen validación externa.')
# %% md
# 2. Permutación del límite de crédito
#
# H0: las medias poblacionales son iguales; H1: son diferentes. Estadístico Welch t bilateral, con tamaños fijos, 20.000 reasignaciones aleatorias sin reemplazo dentro de cada permutación. Bajo distribuciones idénticas las etiquetas son intercambiables; con varianzas diferentes, la studentización permite una justificación asintótica (Chung & Romano, 2013). No es una prueba causal. Reportamos (b+1)/(P+1) y su resolución finita, no p=0 (Phipson & Smyth, 2010).
# %%
pool=np.r_[x1,x0]/1000
n1,n0=len(x1),len(x0)
def t_from_sums(s1_,q1_,n1_,s0_,q0_,n0_):
    v1=(q1_-s1_**2/n1_)/(n1_-1)
    v0=(q0_-s0_**2/n0_)/(n0_-1)
    return (s1_/n1_-s0_/n0_)/np.sqrt(v1/n1_+v0/n0_)
sq=pool**2; sk, qk=pool.sum(),sq.sum()
null=np.empty(P)
for i in range(P):
    take=streams[6].choice(len(pool),n1,replace=False)
    s,q=pool[take].sum(),sq[take].sum()
    null[i]=t_from_sums(s,q,n1,sk-s,qk-q,n0)
test=st.ttest_ind(x1,x0,equal_var=False)
assert np.isclose(test.statistic,old_tests.loc['LIMIT_BAL','t'])
assert np.isclose(np.log(test.pvalue),np.log(old_tests.loc['LIMIT_BAL','p']))
b=int((np.abs(null)>=abs(test.statistic)).sum())
perm=pd.DataFrame([dict(n_default=n1,n_no_default=n0,estadistico=test.statistic,permutaciones=P,extremos=b,p_permutacion=(b+1)/(P+1),resolucion=1/(P+1),p_welch_S1=test.pvalue,d_S1=old_tests.loc['LIMIT_BAL','d'],sd_default=x1.std(ddof=1),sd_no_default=x0.std(ddof=1))])
export(perm,'02_permutacion')
pd.DataFrame({'t_nulo':null}).to_csv(out/'02_distribucion_nula.csv',index=False)
plt.figure(figsize=(9,3.1)); plt.hist(null,bins=55,color=blue,alpha=.87)
plt.axvline(test.statistic,color=red,ls='--',lw=2,label=f't observado = {test.statistic:.2f}')
plt.axvline(-test.statistic,color=red,ls=':',lw=1.5,label='Umbral bilateral opuesto')
plt.xlabel('Estadístico t de Welch'); plt.ylabel('Frecuencia'); plt.legend(loc='upper left',frameon=False)
save('02_permutacion')
print(f'{b} excedencias; p de permutación = {(b+1)/(P+1):.8f}; p clásico = {test.pvalue:.3g}. Comparar decisión a 5%, no magnitud en la cola extrema.')
# %% md
# 3. Estabilidad de cinco correlaciones de S1
#
# Se seleccionan relaciones con pertinencia para S3: señal de atraso, límite, pagos, edad y redundancia de facturas. Spearman se calcula con rangos medios para empates; bootstrap por pares completos, 20.000 remuestras por par, preservando el vínculo dentro de cada fila. El IC es percentil, marginal (no simultáneo). Se distingue estabilidad de signo (IC no cruza cero) y estabilidad práctica: |ρ| ≥ 0,05 en todo el IC, criterio descriptivo definido para esta comparación, no umbral universal. Rango que cruza cero no prueba ausencia de asociación.
# %%
pairs=[('PAY_0','DEFAULT'),('LIMIT_BAL','DEFAULT'),('PAY_AMT1','DEFAULT'),('AGE','DEFAULT'),('BILL_AMT1','BILL_AMT2')]
rr=[]; rd={}
def spear_boot(values,rng):
    # Rangos en la remuestra, no los rangos fijos del original.
    _,a=np.unique(values[:,0],return_inverse=True)
    _,b_=np.unique(values[:,1],return_inverse=True)
    na,nb=int(a.max()+1),int(b_.max()+1)
    n=len(a)
    center=n/2
    z=np.empty(B)
    for i in range(B):
        idx=rng.integers(0,n,n)
        ai,bi=a[idx],b_[idx]
        ca,cb=np.bincount(ai,minlength=na),np.bincount(bi,minlength=nb)
        ra=np.cumsum(ca)-ca*.5-center
        rb=np.cumsum(cb)-cb*.5-center
        z[i]=np.sum(ra[ai]*rb[bi])/np.sqrt(np.sum(ca*ra**2)*np.sum(cb*rb**2))
    return z
for i,(a,b_) in enumerate(pairs):
    values=df[[a,b_]].dropna().to_numpy()
    r=st.spearmanr(*values.T).statistic
    assert np.isclose(r,old_rho.loc[a,b_],atol=1e-8)
    draws=spear_boot(values,streams[7+i]); rd[a+' × '+b_]=draws
    lo,hi=np.quantile(draws,[.025,.975])
    rr.append([a,b_,len(values),old_rho.loc[a,b_],r,lo,hi,lo*hi>0,lo>=.05 or hi<=-.05])
corr=pd.DataFrame(rr,columns=['x','y','n','rho_S1','rho','li','ls','signo_estable','sobre_umbral_005'])
export(corr,'03_correlaciones')
pd.DataFrame(rd).to_csv(out/'03_remuestras_correlaciones.csv.gz',index=False,compression={'method':'gzip','mtime':0})
_,a=plt.subplots(figsize=(8.2,3.15))
for i,row in corr.iterrows():
    color=blue if row.signo_estable else red
    a.hlines(i,row.li,row.ls,color=color,lw=3)
    a.scatter(row.rho,i,color=color,s=34,zorder=3)
a.axvline(0,color='black',lw=.8,ls='--'); a.axvspan(-.05,.05,color='gray',alpha=.13)
a.set(yticks=range(len(corr)),yticklabels=[f'{x} / {y}' for x,y in pairs],xlabel='ρ de Spearman e IC percentil 95%')
a.invert_yaxis(); a.grid(axis='x',alpha=.2)
save('03_correlaciones')
for row in rr:
    print(row[0],row[1],'signo estable' if row[-2] else 'signo no concluyente','supera el umbral en todo el IC' if row[-1] else 'no supera el umbral en todo el IC')
# %% md
# 4. Monte Carlo y datos sintéticos
#
# Se simulan 100.000 carteras para cada escenario, de 1.000 clientes cada una, calibradas a la tasa observada en S1 (22,12%). Base: defaults independientes, D ~ Binomial(1.000,p). Estrés: p varía por cartera con Beta(pκ,(1−p)κ), κ=1/ρ−1, ρ=0,01 supuesto ilustrativo. D condicional es binomial. Conserva E[D] pero añade dependencia intraclase y sobredispersión. El umbral D≥250 se fijó como escenario, no como recomendación financiera. Se incluyen las carteras sintéticas y 2.000 clientes artificiales independientes adicionales, con límite simulado desde el soporte empírico categórico por estado y sin ID reales. El archivo de clientes es una demostración, no la entrada al modelo agregado. No se modela pérdida monetaria: no hay LGD ni saldo expuesto al incumplir.
# %%
N, cutoff, rho=1000,250,.01
kap=1/rho-1; aa,bb=p0*kap,(1-p0)*kap
p_lat=streams[13].beta(aa,bb,size=M)
d_base=streams[12].binomial(N,p0,M)
d_stress=streams[13].binomial(N,p_lat)
dfsim=pd.DataFrame({'iteracion':np.arange(1,M+1),'default_base':d_base,'default_estres':d_stress,'prob_latente_estres':p_lat})
dfsim.to_csv(synt/'carteras_monte_carlo.csv.gz',index=False,float_format='%.10g',compression={'method':'gzip','mtime':0})
def synthetic_customers():
    rng=streams[14]
    z=rng.binomial(1,p0,2000)
    lim=np.empty(len(z))
    for k,x in [(0,x0),(1,x1)]:
        values,counts=np.unique(x,return_counts=True)
        lim[z==k]=rng.choice(values,size=int((z==k).sum()),p=counts/counts.sum())
    return pd.DataFrame({'id_sintetico':np.arange(1,len(z)+1),'default_sintetico':z,'limite_sintetico_NTD':lim})
synthetic_customers().to_csv(synt/'clientes_sinteticos.csv',index=False)
lines=[]; ss=[]
for name,values,dist in [('Independencia',d_base,st.binom(N,p0)),('Estrés beta-binomial',d_stress,st.betabinom(N,aa,bb))]:
    truth=dist.sf(cutoff-1)
    for n in [100,500,1000,2000,5000,10000,20000,50000,100000]:
        pre=values[:n]
        tail=np.mean(pre>=cutoff)
        li,ls=wilson(int((pre>=cutoff).sum()),n)
        lines.append([name,n,pre.mean(),pre.std(ddof=1)/np.sqrt(n),tail,truth,np.sqrt(tail*(1-tail)/n),li,ls])
    ss.append([name,M,values.mean(),values.std(ddof=1),dist.mean(),dist.std(),*np.quantile(values,[.025,.975]),np.mean(values>=cutoff),truth,abs(np.mean(values>=cutoff)-truth)])
mc=pd.DataFrame(ss,columns=['escenario','iteraciones','media','sd','media_teorica','sd_teorica','q025','q975','prob_ge250','prob_teorica','error_abs'])
conv=pd.DataFrame(lines,columns=['escenario','iteraciones','media_acum','mcse_media','prob_ge250','prob_teorica','mcse_prob','wilson_li','wilson_ls'])
export(mc,'04_resumen_mc'); export(conv,'04_convergencia')
_,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
for i,(name,fm) in enumerate(conv.groupby('escenario',sort=False)):
    c=[blue,red][i]
    axes[0].plot(fm.iteraciones,fm.media_acum,color=c,marker='o',ms=3,label=name)
    axes[1].plot(fm.iteraciones,100*fm.prob_ge250,color=c,marker='o',ms=3)
    axes[1].axhline(100*fm.prob_teorica.iloc[0],color=c,ls=':',alpha=.8)
    axes[2].plot(fm.iteraciones,fm.mcse_media,color=c,marker='o',ms=3)
axes[0].axhline(N*p0,color='black',ls=':',label='Media teórica común')
for a,t,l in zip(axes,['Media acumulada','Probabilidad de ≥250','Error Monte Carlo'],['Incumplimientos','Probabilidad (%)','MCSE de la media']):
    a.set(xscale='log',title=t,xlabel='Carteras simuladas',ylabel=l); a.grid(alpha=.23)
axes[2].set_yscale('log'); axes[0].legend(frameon=False,fontsize=8)
save('04_convergencia')
_,a=plt.subplots(figsize=(8.4,3.1)); bins=np.arange(min(d_stress.min(),d_base.min())//5*5,max(d_stress.max(),d_base.max())+6,5)
a.hist(d_stress,bins=bins,density=True,alpha=.56,color=red,label='Estrés')
a.hist(d_base,bins=bins,density=True,alpha=.70,color=blue,label='Independencia')
a.axvline(cutoff,color=navy,ls='--',label='Umbral de 250')
a.set(xlabel='Cantidad de incumplimientos por 1.000 clientes',ylabel='Densidad'); a.legend(frameon=False)
save('05_distribucion_mc')
print('Las líneas punteadas son referencias teóricas; la convergencia del error numérico no valida que el escenario describa una cartera real.')
# %% md
# 5. Sensibilidad, valores atípicos e influencia
#
# Comparar estimandos alternativos con el análisis principal sin sustituirlo. Se usan vallas IQR globales, winsorización global al 1% y 99%, media recortada 5% por grupo (Yuen) y eliminación diagnóstica del 1% de mayor influencia individual. No se descartan saldos válidos de la base. El efecto de omitir una fila se obtiene exactamente para la diferencia de medias. Se evalúa además el escenario extremo de faltantes usando límites plausibles dentro del soporte observado, y se muestra la relación de facturación de S3 con VIF en casos completos.
# %%
from scipy.stats import trim_mean
sens=[]
def sensrow(name,a,b_,trim=0):
    res=st.ttest_ind(a,b_,equal_var=False,trim=trim)
    val=trim_mean(a,trim)-trim_mean(b_,trim)
    ci=res.confidence_interval(.95)
    sens.append([name,len(a),len(b_),val,ci.low,ci.high,(f"{res.pvalue:.8g}" if res.pvalue>0 else "<1e-300"),val-delta])
q1,q3=np.quantile(pool*1000,[.25,.75]); low,high=q1-1.5*(q3-q1),q3+1.5*(q3-q1)
p01,p99=np.quantile(pool*1000,[.01,.99])
sensrow('Casos disponibles',x1,x0)
sensrow('Sin extremos: vallas 1,5 RIC',x1[(x1>=low)&(x1<=high)],x0[(x0>=low)&(x0<=high)])
sensrow('Winsorización global 1%-99%',np.clip(x1,p01,p99),np.clip(x0,p01,p99))
sensrow('Media recortada 5% por grupo',x1,x0,trim=.05)
influ=g[['ID','DEFAULT','LIMIT_BAL']].copy()
influ['cambio_al_omitir_NTD']=np.where(influ.DEFAULT.eq(1),(x1.mean()-influ.LIMIT_BAL)/(n1-1),(influ.LIMIT_BAL-x0.mean())/(n0-1))
influ['cambio_abs_NTD']=influ.cambio_al_omitir_NTD.abs()
influ=influ.sort_values(['cambio_abs_NTD','ID'],ascending=[False,True])
rmids=influ.head(int(np.ceil(.01*len(g)))).ID
remaining=g.loc[~g.ID.isin(rmids)]
sensrow('Sin 1% más influyente',remaining.loc[remaining.DEFAULT.eq(1),'LIMIT_BAL'].to_numpy(),remaining.loc[remaining.DEFAULT.eq(0),'LIMIT_BAL'].to_numpy())
sensitivity=pd.DataFrame(sens,columns=['escenario','n_default','n_no_default','diferencia_NTD','li','ls','p_aproximado','cambio_NTD'])
export(sensitivity,'05_sensibilidad')
export(influ.head(25),'05_influencia_top25')
miss=df.groupby('DEFAULT').LIMIT_BAL.agg(total='size',observados='count',suma='sum').reset_index()
miss['faltantes']=miss.total-miss.observados
miss['porcentaje_faltante']=100*miss.faltantes/miss.total
export(miss,'05_faltantes_limite')
vmin,vmax=pool.min()*1000,pool.max()*1000
m1,m0=[miss.loc[miss.DEFAULT.eq(k)].iloc[0] for k in (1,0)]
def fill(m,v):
    return (m.suma+m.faltantes*v)/m.total
bounds=[fill(m1,vmin)-fill(m0,vmax),fill(m1,vmax)-fill(m0,vmin)]
export(pd.DataFrame([dict(min_NTD=vmin,max_NTD=vmax,contraste_extremo_inferior=bounds[0],contraste_extremo_superior=bounds[1],valla_RIC_inferior=low,valla_RIC_superior=high,p01=p01,p99=p99)]),'05_limites_escenarios')
bills=[f'BILL_AMT{i}' for i in range(1,7)]
bill=df[bills].dropna()
mat=bill.to_numpy(float)
mat=(mat-mat.mean(0))/mat.std(0,ddof=1)
vif=[]
for j in range(mat.shape[1]):
    xx=np.delete(mat,j,axis=1)
    yy=mat[:,j]
    resid=yy-xx@np.linalg.lstsq(xx,yy,rcond=None)[0]
    vif.append(np.sum(yy**2)/np.sum(resid**2))
export(pd.DataFrame({'variable':bills,'n':len(bill),'VIF':vif}),'06_vif_facturas')
_,ax=plt.subplots(1,2,figsize=(11,3.4),gridspec_kw={'width_ratios':[1,2]},layout='constrained')
ax[0].boxplot([x1/1000,x0/1000],tick_labels=['Incumple','No incumple'],showfliers=True,flierprops={'markersize':2,'alpha':.3})
ax[0].axhline(high/1000,color=red,ls='--',lw=1); ax[0].set_ylabel('Límite (miles de NT$)')
for i,r in sensitivity.iterrows():
    ax[1].hlines(i,r.li/1000,r.ls/1000,color=blue,lw=3)
    ax[1].scatter(r.diferencia_NTD/1000,i,color=navy,s=24)
ax[1].axvline(delta/1000,color=red,ls='--',lw=1); ax[1].set(yticks=range(len(sensitivity)),yticklabels=sensitivity.escenario,xlabel='Contraste e IC 95% (miles de NT$)'); ax[1].invert_yaxis()
save('06_sensibilidad')
print('Los IC de escenarios intervenidos son diagnósticos condicionales, no IC pos-selección; el recorte cambia el estimando. Las cotas por faltantes no son IC.')
# %% md
# 6. Comprobaciones y traspaso a S3
#
# Mantener el sentido del contraste y la tasa observada, sin convertir estas asociaciones en causalidad o validez predictiva. Revisar facturas colineales antes de modelar; correlación alta no justifica borrar por sí sola. Evaluar agregados, selección por grupos o regularización dentro del entrenamiento; documentar cambios. Separar clientes en entrenamiento y validación estratificada; toda imputación dentro de cada pliegue. Usar la verdad MCAR reservada solo para evaluar la imputación, no como predictor. Conservar registros extremos defendibles y comparar métricas explicativas y predictivas con y sin tratamientos robustos. Comparar calibración, Brier, PR-AUC y ROC-AUC en validación, distinguiendo efecto estadístico y utilidad.
# %%
# Verificación de invariantes y contraste contra resultados teóricos/S1.
assert len(bo)==5 and all(len(v)==B for v in boot_store.values())
assert len(null)==P and np.isfinite(null).all()
assert len(corr)==5 and all(len(v)==B and np.isfinite(v).all() for v in rd.values())
assert len(dfsim)==M and ((dfsim[['default_base','default_estres']]>=0)&(dfsim[['default_base','default_estres']]<=N)).all().all()
assert (bo.bca_ls>bo.bca_li).all() and (sensitivity.diferencia_NTD<0).all()
last=conv[conv.iteraciones.eq(M)]
assert np.all(np.abs(last.prob_ge250-last.prob_teorica) < 6*last.mcse_prob)
assert hashlib.sha256(f.read_bytes()).hexdigest()==sha
summary=pd.DataFrame([
    ['Tasa de incumplimiento',p0,'Calibración de escenarios; no extrapolar fuera de la muestra.'],
    ['Límite: diferencia 1−0',delta,'Sentido robusto; reportar magnitud y sensibilidad.'],
    ['Edad: d de S1',old_tests.loc['AGE','d'],'Efecto pequeño; no priorizar por p nominal.'],
    ['VIF máximo de facturas',max(vif),'Revisar redundancia antes de modelar.']
],columns=['insumo','valor','recomendacion'])
export(summary,'06_insumos_S3')
meta=dict(base_sha256=sha,n=len(df),default_n=int(y.sum()),seed=42,bootstrap=B,permutaciones=P,carteras_por_escenario=M,clientes_cartera=N,umbral=cutoff,rho_estres=rho,
          versiones={m:__import__(m).__version__ for m in ['numpy','pandas','scipy','matplotlib']},python=sys.version.split()[0])
(out/'06_reproducibilidad.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
print('CONTROL FINAL: se verificaron la base intacta, los conteos de simulación, las cifras S1 y las referencias teóricas.')
# %% md
# Referencias
#
# Chung, E., & Romano, J. P. (2013). Exact and asymptotically robust permutation tests. *The Annals of Statistics, 41*(2), 484–507. https://doi.org/10.1214/13-AOS1090
#
# Efron, B. (1987). Better bootstrap confidence intervals. *Journal of the American Statistical Association, 82*(397), 171–185. https://doi.org/10.1080/01621459.1987.10478410
#
# Phipson, B., & Smyth, G. K. (2010). Permutation p-values should never be zero: Calculating exact p-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology, 9*(1), Article 39. https://doi.org/10.2202/1544-6115.1585
#
# Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association, 22*(158), 209–212. https://doi.org/10.1080/01621459.1927.10502953
#
# Yeh, I.-C. (2009). *Default of credit card clients* [Conjunto de datos]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
#
# Yuen, K. K. (1974). The two-sample trimmed t for unequal population variances. *Biometrika, 61*(1), 165–170. https://doi.org/10.1093/biomet/61.1.165
