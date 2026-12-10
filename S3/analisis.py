# %% md
# # Sumativa 3 · Cierre y comunicación del proyecto
# **MCDI501 · UNAB · Grupo 9 · Pamela Espinoza Díaz**
#
# ¿Qué variables ayudan a identificar el incumplimiento del mes siguiente en la base de tarjetas de crédito de Taiwán? El análisis integra S1 y S2, contrasta tres logísticas y cuantifica incertidumbre. Es un ejercicio retrospectivo, no una política de aprobación.
#
# **Trazabilidad:** S1→S2 aportó 22,12 % de incumplimiento, la diferencia de límite y la estabilidad de PAY_0, LIMIT_BAL y PAY_AMT1. S2 detectó redundancia entre facturas (Spearman 0,911 para meses 1/2) y no confirmó una asociación marginal de AGE (IC de Spearman cruza 0). S3 incluye una sola factura como máximo, usa AGE solo como candidato ajustado y no como evidencia confirmada. Los dos CSV de S1 quedan intactos.
# %%
from pathlib import Path
import os, hashlib, json, platform, warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_curve, brier_score_loss, average_precision_score)
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

limiter = threadpool_limits(1)
SEED, B = 42, 2000
ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p/'S1/datos/datos_procesados.csv').is_file())
R = ROOT/'S3/resultados'
F = ROOT/'S3/figuras'
for p in (R,F): p.mkdir(parents=True, exist_ok=True)
def save(df,name):
    df.to_csv(R/f'{name}.csv', index=False, float_format='%.10g')
    return df
def show(df, n=12):
    try:
        from IPython.display import display
        display(df.head(n).round(4))
    except ImportError:
        print(df.head(n).round(4).to_string(index=False))
def img(name):
    if 'get_ipython' in globals():
        from IPython.display import Image, display
        display(Image(filename=str(F/f'{name}.png'),width=820))
def outfig(fig,name):
    fig.savefig(F/f'{name}.png',dpi=152,bbox_inches='tight',facecolor='white')
    plt.close(fig)
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
    'axes.titleweight':'bold','axes.labelsize':10,'font.size':10,'savefig.pad_inches':.15})
C=['#145870','#bd4c3e','#546a3d']
source = ROOT/'S1/datos/datos_procesados.csv'
sha=hashlib.sha256(source.read_bytes()).hexdigest()
assert sha=='6875521acbf5b44ee9f2c2164a123239a18a9d3d309370e785fbff897ec30296', 'La base no coincide con S1'
D=pd.read_csv(source).set_index('ID')
assert len(D)==30000 and D.index.is_unique and D.DEFAULT.sum()==6636
tr,te=train_test_split(D.index.to_numpy(),test_size=.30,stratify=D.DEFAULT,random_state=SEED)
assert len(tr)==21000 and len(te)==9000 and not set(tr)&set(te)
training,testing=D.loc[tr].copy(),D.loc[te].copy()
def parts(tr,te):
    return pd.concat([pd.DataFrame({'ID':tr,'particion':'entrenamiento'}),pd.DataFrame({'ID':te,'particion':'prueba'})])
save(parts(tr,te),'01_particion')
prev = pd.read_csv(ROOT/'S2/resultados/01_intervalos.csv')
prevcor = pd.read_csv(ROOT/'S2/resultados/03_correlaciones.csv')
mc = pd.read_csv(ROOT/'S2/resultados/04_resumen_mc.csv')
pm = pd.read_csv(ROOT/'S2/resultados/02_permutacion.csv')
sp = pd.read_csv(ROOT/'S1/resultados/spearman.csv',index_col=0)
show(prev[['estimando','estimacion','bca_li','bca_ls']]); show(prevcor);show(mc);show(pm)
print('SHA-256:',sha,' | Entrenamiento/prueba:',len(tr),len(te))
# %% md
# ## 1 · Faltantes controlados e imputación
# S1 incorporó faltantes por diseño MCAR mediante máscara aleatoria reproducible (42): 3.600 en LIMIT_BAL y 3.600 en BILL_AMT1. No se infiere MCAR para un sistema real. Los regresores se eligieron por Spearman de S1 y la validación del par de facturas en S2. Ningún predictor de imputación usa DEFAULT ni el archivo de verdades. Todos están completos.
#
# Ajustamos OLS en observaciones con respuesta observada del entrenamiento. Para LIMIT_BAL acotamos a los límites observados en entrenamiento (solo imputados); no discretizamos. BILL_AMT1 conserva signos. La mediana y los coeficientes se aprenden en entrenamiento; en validación interna se vuelven a aprender por fold. Se evalúa R², MAE y RMSE sobre valores artificialmente ocultos de prueba mediante las verdades de S1, solo después de congelar decisiones.
# %%
targets={
 'LIMIT_BAL':['PAY_2','PAY_3','PAY_AMT6','PAY_AMT5','AGE'],
 'BILL_AMT1':['BILL_AMT2','PAY_AMT1','PAY_AMT2','PAY_2']}
assert D[list(targets)].isna().sum().eq(3600).all()
assert set(D.columns[D.isna().any()])==set(targets)
for target,cols in targets.items():
    assert 'DEFAULT' not in cols and not D[cols].isna().any().any()
save(pd.DataFrame([(t,c,sp.loc[t,c]) for t,cols in targets.items() for c in cols],
                  columns=['variable','predictor','rho_s1']),'02_predictores_imputacion')
ST=['eliminacion','mediana','regresion']
def imputer(df):
    cache={}
    for t,cols in targets.items():
        o=df.loc[df[t].notna()]; x=o[cols].to_numpy(float); mu=x.mean(0); sd=x.std(0)
        Z=np.c_[np.ones(len(x)),(x-mu)/sd]
        yy=o[t].to_numpy(float)
        b=np.linalg.lstsq(Z,yy,rcond=None)[0]
        cache[t]=(mu,sd,b,yy.min(),yy.max(),np.median(yy),Z,yy)
    return cache
def impute(df,cache,mode):
    if mode=='eliminacion':return df.dropna(subset=list(targets)).copy()
    y=df.copy()
    for t,cols in targets.items():
        mu,sd,b,lo,hi,med,*_=cache[t]; m=y[t].isna()
        if mode=='mediana':
            y.loc[m,t]=med
        else:
            xx=(y.loc[m,cols].to_numpy(float)-mu)/sd
            pred=b[0]+xx@b[1:]
            y.loc[m,t]=np.clip(pred,lo,hi) if t=='LIMIT_BAL' else pred
    return y
cache=imputer(training)
def bp(res,Z):
    y=res**2
    fit=Z@np.linalg.lstsq(Z,y,rcond=None)[0]
    r2=1-np.sum((y-fit)**2)/np.sum((y-y.mean())**2)
    return stats.chi2.sf(len(y)*max(r2,0),Z.shape[1]-1)
ols=[]
ols_b=[]
for t,cols in targets.items():
    mu,sd,b,lo,hi,med,Z,y=cache[t]
    fit=Z@b;e=y-fit; n=len(y)
    ols.append([t,n,1-np.sum(e**2)/np.sum((y-y.mean())**2),bp(e,Z),stats.jarque_bera(e).pvalue,np.corrcoef(fit,e)[0,1]])
    for col,coef in zip(['constante',*cols],b):ols_b.append([t,col,coef])
ols=save(pd.DataFrame(ols,columns=['variable','n_ols','R2_train','p_BP','p_JB','cor_ajuste_residuo']),'03_supuestos_ols')
save(pd.DataFrame(ols_b,columns=['variable','termino_predictor_estandarizado','coef_NTD']),'03_coeficientes_ols')
show(ols)
tr_sets={m:impute(training,cache,m) for m in ST}
te_sets={m:impute(testing,cache,m) for m in ST}
counts=[]
dist=[]
corrs=[]
pairs=[('BILL_AMT1','BILL_AMT2'),('LIMIT_BAL','PAY_AMT6'),('LIMIT_BAL','DEFAULT')]
for mode in ['casos_disponibles',*ST]:
    for part,orig,sets in [('train',training,tr_sets),('test',testing,te_sets)]:
        df=orig if mode=='casos_disponibles' else sets[mode]
        for t in targets:
            a=df[t].dropna()
            counts.append([mode,part,t,len(df),int(orig[t].isna().sum()) if mode in ST[1:] else 0,int(df[t].isna().sum())])
            dist.append([mode,part,t,len(a),a.mean(),a.std(),*a.quantile([.1,.5,.9]).tolist()])
        for x,y in pairs:
            rho=df[[x,y]].corr(method='spearman').iloc[0,1]
            corrs.append([mode,part,x,y,sp.loc[x,y],rho,rho-sp.loc[x,y]])
counts=save(pd.DataFrame(counts,columns=['estrategia','particion','variable','n_filas','imputados','faltantes_remanentes']),'04_cobertura')
dist=save(pd.DataFrame(dist,columns=['estrategia','particion','variable','n','media','sd','p10','p50','p90']),'04_distribuciones')
corrs=save(pd.DataFrame(corrs,columns=['estrategia','particion','x','y','rho_s1','rho','delta_s1']),'04_correlaciones')
show(counts,16)
# %% md
# ## 2 · Tres modelos, selección y ponderación
# Se predefine regresión para el contraste estructural: conserva sujetos y aprovecha la estructura temporal de facturas. Se audita luego frente a mediana y eliminación sin cambiar el modelo elegido mirando el test.
#
# M1 toma tres variables validadas y BILL_AMT1 como control de saldo. M2 aplica stepwise bidireccional por bloques (entrada y salida si reduce AIC). M3 recorre la trayectoria hacia atrás por BIC y exige un máximo de cuatro bloques para representar una alternativa operativamente reducida; el BIC del camino completo se conserva. AIC/BIC se calculan sin pesos sobre las mismas filas y la misma verosimilitud; las especificaciones se reajustan con clases balanceadas para clasificación. No se usa el test para estratificar fuera de la partición inicial, seleccionar variables, calibrar ni elegir umbral.
#
# Se preservan extremos válidos y facturas negativas. Pagos se transforman con log(1+x) por asimetría; las demás variables numéricas permanecen en escala lineal. Se estandariza usando la media y desviación de entrenamiento. PAY_0 y PAY_2 se codifican en tres indicadores (1, 2 y 3+; referencia ≤0). No hay ID en el diseño. Variables sociodemográficas se excluyen del uso principal; AGE entra solo como candidato exploratorio, sin evaluar equidad por ello.
# %%
BLOCKS={'PAY_0':['PAY_0:1','PAY_0:2','PAY_0:3+'],'LIMIT_BAL':['LIMIT_BAL'],
    'PAY_AMT1':['PAY_AMT1'],'BILL_AMT1':['BILL_AMT1'],
    'PAY_2':['PAY_2:1','PAY_2:2','PAY_2:3+'],'AGE':['AGE'],
    'PAY_AMT2':['PAY_AMT2'],'PAY_AMT6':['PAY_AMT6']}
M1=['PAY_0','LIMIT_BAL','PAY_AMT1','BILL_AMT1']
NUM=[k for k,v in BLOCKS.items() if len(v)==1]
def raw_transform(df):
    out=pd.DataFrame(index=df.index)
    for k in NUM:
        out[k]=np.log1p(df[k]) if k.startswith('PAY_AMT') else df[k]
    for k in ['PAY_0','PAY_2']:
        a=df[k]
        for u,v in zip(BLOCKS[k],[a==1,a==2,a>=3]):out[u]=v.astype(float)
    return out
def prepare(train,test):
    a,b=map(raw_transform,(train,test))
    mu,sd=a[NUM].mean(),a[NUM].std(ddof=0)
    assert (sd>0).all()
    a[NUM]=(a[NUM]-mu)/sd
    b[NUM]=(b[NUM]-mu)/sd
    return a,b,mu,sd
def columns(terms):
    return [c for t in terms for c in BLOCKS[t]]
def matrix(x,terms):
    return np.c_[np.ones(len(x)),x[columns(terms)].to_numpy(float)]
def weights(y):
    k=np.bincount(y.astype(int),minlength=2)
    return len(y)/(2*k)
def logit(X,y,w=None,start=None,detail=False):
    w=np.ones(len(y)) if w is None else np.broadcast_to(w,len(y))
    b=np.zeros(X.shape[1]) if start is None else np.array(start,copy=True)
    for it in range(45):
        eta=X@b;p=expit(eta); h=w*np.maximum(p*(1-p),1e-12)
        H=(X.T*h)@X; g=X.T@(w*(y-p))
        step=np.linalg.solve(H,g)
        b+=step
        if np.max(np.abs(step))<1e-8:break
    else:
        raise RuntimeError('Regresión logística no convergió')
    eta=X@b;p=expit(eta)
    ll=float(w@(y*eta-np.logaddexp(0,eta)))
    if not detail:return b,ll
    var=np.maximum(p*(1-p),1e-12)
    inv=np.linalg.inv((X.T*(w*var))@X)
    sc=X*(w*(y-p))[:,None]
    robust=inv@(sc.T@sc)@inv*len(y)/(len(y)-X.shape[1])
    return b,ll,robust,inv,p
def specs(x,y,where='total',trace=False):
    memo={}; steps=[]
    def order(ids):return tuple(k for k in BLOCKS if k in ids)
    def criteria(ids):
        ids=order(ids)
        if ids not in memo:
            z=matrix(x,ids);b,l=logit(z,y)
            memo[ids]=(-2*l+2*len(b),-2*l+np.log(len(y))*len(b))
        return memo[ids]
    def remember(name,i,z):
        steps.append([where,name,i,' + '.join(z),len(z),*criteria(z)])
    cur=(); i=0;remember('AIC',i,cur)
    while True:
        opts=[order((*cur,k)) if k not in cur else order(set(cur)-{k}) for k in BLOCKS]
        new=min(opts,key=lambda z:(criteria(z)[0],z))
        if criteria(new)[0]>=criteria(cur)[0]-1e-7:break
        cur=new;i+=1;remember('AIC',i,cur)
    full=tuple(BLOCKS); path=[full];remember('BIC',0,full)
    while len(path[-1])>1:
        z=path[-1]
        new=min([order(set(z)-{k}) for k in z],key=lambda u:(criteria(u)[1],u))
        path.append(new);remember('BIC',len(path)-1,new)
    red=min([z for z in path if len(z)<=4],key=lambda z:(criteria(z)[1],z))
    return {'M1':tuple(M1),'M2':cur,'M3':red},steps,criteria
def mets(y,p,t=.5):
    pred=p>=t
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return [len(y),roc_auc_score(y,p),accuracy_score(y,pred),precision_score(y,pred,zero_division=0),
            recall_score(y,pred),f1_score(y,pred),average_precision_score(y,p),tn,fp,fn,tp]
metric_cols=['n','AUC','accuracy','precision','recall','F1','AP','TN','FP','FN','TP']
cv=[];traces=[]
for k,(u,v) in enumerate(StratifiedKFold(3,shuffle=True,random_state=SEED).split(training,training.DEFAULT),1):
    a0,b0=training.iloc[u],training.iloc[v]
    fi=imputer(a0)
    a,b,*_=prepare(impute(a0,fi,'regresion'),impute(b0,fi,'regresion'))
    y=a0.DEFAULT.to_numpy(); yy=b0.DEFAULT.to_numpy()
    spec,trace,_=specs(a,y,f'fold{k}');traces+=trace
    for key,terms in spec.items():
        co,_=logit(matrix(a,terms),y,weights(y)[y])
        cv.append([k,key,' + '.join(terms),*mets(yy,expit(matrix(b,terms)@co))])
cv=save(pd.DataFrame(cv,columns=['fold','modelo','bloques',*metric_cols]),'05_validacion_interna')
cvsum=cv.groupby('modelo',as_index=False)[['AUC','accuracy','precision','recall','F1','AP']].mean()
best_auc=cvsum.AUC.max()
# Prioridad definida antes del test: AUC ±0,005 y recall ±0,015 del mejor candidato comparable; desempate por parsimonia M3, M1, M2.
ok=cvsum[cvsum.AUC>=best_auc-.005]
chosen=min(ok.loc[ok.recall>=ok.recall.max()-.015,'modelo'],key=['M3','M1','M2'].index)
save(cvsum,'05_validacion_resumen')
X,V,mu,sd=prepare(tr_sets['regresion'],te_sets['regresion'])
Y=training.DEFAULT.to_numpy(); T=testing.DEFAULT.to_numpy()
W=weights(Y); assert 2.24 < W[1] < 2.28
SP,trace,crit=specs(X,Y);traces+=trace
save(pd.DataFrame(traces,columns=['muestra','criterio','paso','bloques','n_bloques','AIC','BIC']),'06_trayectoria_seleccion')
spdf=save(pd.DataFrame([[k,' + '.join(s),len(columns(s)),*crit(s)] for k,s in SP.items()],
                       columns=['modelo','bloques','n_coef_sin_intercepto','AIC','BIC']),'06_modelos')
show(cvsum);show(spdf)
print('Modelo seleccionado antes de abrir test:',chosen,' | pesos:',W)
fits={};metslist=[];coeffs=[];curves=[]; preds=[]
def interval_rows(k,terms,f,part=None):
    b,_,cov,*_=f
    z=stats.norm.ppf(.975)*np.sqrt(np.diag(cov))
    for label,v,l,u in zip(['Intercepto']+columns(terms),b,b-z,b+z):
        yield [k,label,v,l,u,np.exp(v),np.exp(l),np.exp(u)] if part is None else [k,part,label,v,l,u,np.exp(v),np.exp(l),np.exp(u)]
for key,terms in SP.items():
    a,b=matrix(X,terms),matrix(V,terms)
    fit=logit(a,Y,W[Y],detail=True); fits[key]=fit
    coeffs.extend(interval_rows(key,terms,fit))
    for part,y,z,ids in [('train',Y,a,tr),('test',T,b,te)]:
        p=expit(z@fit[0]);metslist.append([key,part,*mets(y,p)])
        fpr,tpr,t=roc_curve(y,p)
        curves.extend(zip([key]*len(t),[part]*len(t),fpr,tpr,t))
        if part=='test':preds.append(pd.DataFrame({'ID':ids,'modelo':key,'DEFAULT':y,'score':p,'pred':(p>=.5).astype(int)}))
coef_cols=['modelo','termino','beta','wald_li','wald_ls','OR','OR_wald_li','OR_wald_ls']
co=save(pd.DataFrame(coeffs,columns=coef_cols),'07_coeficientes_tres_modelos')
metrics=save(pd.DataFrame(metslist,columns=['modelo','particion',*metric_cols]),'07_metricas_y_matrices')
roc=save(pd.DataFrame(curves,columns=['modelo','particion','FPR','TPR','umbral']),'07_roc')
save(pd.concat(preds),'07_predicciones_test')
show(metrics);show(co,30)
# %% md
# ## 3 · Impacto de las estrategias y prueba oculta de imputación
# Se mantiene la especificación seleccionada aun cuando cambian los valores imputados. Para que los OR sean comparables, se usa el mismo centro y escala aquí (los del entrenamiento del modelo principal), así como los mismos pesos de clase. Se informa cobertura por estrategia y se comparan todos en exactamente los mismos ID completos de prueba. También se informa el desempeño en la cobertura propia, sin equiparar tamaños.
# %%
S=SP[chosen]; cols=columns(S)
test_common=testing.dropna(subset=list(targets)).index
comp=[]; comcoef=[]
for mode in ST:
    a0,b0=tr_sets[mode],te_sets[mode]
    a,b=map(raw_transform,(a0,b0))
    a[NUM]=(a[NUM]-mu)/sd;b[NUM]=(b[NUM]-mu)/sd
    y=a0.DEFAULT.to_numpy();fit=logit(matrix(a,S),y,W[y],detail=True)
    comcoef.extend(interval_rows(chosen,S,fit,mode))
    for scope,z in [('propia',b0.index),('comun',test_common)]:
        yy=b0.loc[z,'DEFAULT'].to_numpy()
        p=expit(matrix(b.loc[z],S)@fit[0])
        comp.append([mode,scope,len(a),*mets(yy,p)])
comp=save(pd.DataFrame(comp,columns=['estrategia','cohorte_test','n_train',*metric_cols]),'08_impacto_imputacion')
comcoef=save(pd.DataFrame(comcoef,columns=[coef_cols[0],'estrategia',*coef_cols[1:]]),'08_coeficientes_imputacion')
truth=pd.read_csv(ROOT/'S1/datos/verdad_mcar.csv')
assert len(truth)==7200 and not truth.duplicated(['ID','variable']).any()
err=[]; imp_ev=[]
for t in targets:
    h=truth[(truth.variable==t)&truth.ID.isin(te)].set_index('ID')['original']
    assert set(h.index)==set(testing.index[testing[t].isna()])
    yy=h.to_numpy(float)
    for mode in ST[1:]:
        pp=te_sets[mode].loc[h.index,t].to_numpy()
        err.append([t,mode,len(yy),1-np.sum((yy-pp)**2)/np.sum((yy-yy.mean())**2),
                    np.mean(abs(yy-pp)),np.sqrt(np.mean((yy-pp)**2)),np.mean(pp-yy)])
        imp_ev.append(pd.DataFrame({'ID':h.index,'variable':t,'estrategia':mode,'original_reservado':yy,'imputado':pp}))
err=save(pd.DataFrame(err,columns=['variable','estrategia','n_ocultos_test','R2','MAE','RMSE','sesgo_pred_menos_real']),'08_error_imputacion')
save(pd.concat(imp_ev),'08_predicciones_imputacion_auditoria')
show(err);show(comp)
# %% md
# ## 4 · Diagnóstico y bootstrap del modelo seleccionado
# VIF: número de veces que se multiplica la varianza por dependencia entre predictores; comparamos añadir facturas sobre los mismos casos completos de entrenamiento. Si un VIF supera 2, se informa sin forzar el valor orientativo del docente. Para linealidad, se añade un término cuadrático por variable continua (Wald robusto, ajuste Holm), como comprobación parcial de forma, no demostración. Exploramos residuo de devianza firmado y distancia tipo Cook basada en el paso IRLS. Se reduce a un cuarto el peso del 1 % más influyente **solo** como sensibilidad en entrenamiento; se mantiene el soporte de categorías raras y se compara el mismo test.
#
# Bootstrap estratificado por DEFAULT (2.000 réplicas). Se conserva la especificación, los pesos y el preprocesamiento ya ajustado; cada remuestra se toma únicamente del entrenamiento. Las réplicas con separación o problemas de convergencia se registran y excluyen del intervalo, con recuento explícito. Los IC percentiles son condicionales a esas decisiones y no incorporan la incertidumbre completa de selección/imputación; los Wald robustos se presentan como contraste. Un OR es asociación condicional, no causalidad ni cambio directo de probabilidad.
# %%
def vif(a):
    Z=np.c_[np.ones(len(a)),a]
    z=np.asarray(a)
    result=[]
    for j in range(z.shape[1]):
        y=z[:,j];q=np.delete(Z,j+1,axis=1)
        e=y-q@np.linalg.lstsq(q,y,rcond=None)[0]
        result.append(np.sum((y-y.mean())**2)/np.sum(e**2))
    return result
raw=training.dropna(subset=list(targets))
rawa,_,_,_=prepare(raw,raw)
vv=[]
for name,tab in [('una_factura',rawa[columns(M1)]),('seis_facturas',rawa[columns(M1)].assign(**{f'BILL_AMT{i}':raw[f'BILL_AMT{i}'] for i in range(2,7)})),('final',X[cols])]:
    vv.extend(zip([name]*len(tab.columns),tab.columns,vif(tab.to_numpy(float))))
vifd=save(pd.DataFrame(vv,columns=['diseno','termino','VIF']),'09_VIF')
XX=matrix(X,S); VV=matrix(V,S)
b,_,rob,inv,p=fits[chosen]
qdat=[]
for var in S:
    if var not in NUM:continue
    xx=np.c_[XX,X[var].to_numpy()**2]
    f=logit(xx,Y,W[Y],detail=True)
    zz=f[0][-1]/np.sqrt(f[2][-1,-1]);qdat.append([var,f[0][-1],2*stats.norm.sf(abs(zz))])
quad=pd.DataFrame(qdat,columns=['variable','beta_cuadratico','p_Wald'])
if len(quad):
    o=np.argsort(quad.p_Wald.to_numpy())
    adj=np.empty(len(o));adj[o]=np.minimum(1,np.maximum.accumulate((len(o)-np.arange(len(o)))*quad.p_Wald.to_numpy()[o]))
    quad['p_Holm']=adj
save(quad,'09_linealidad_logit')
pr=np.clip(p,1e-12,1-1e-12)
lev=np.sum((XX@inv)*XX,axis=1)*W[Y]*pr*(1-pr)
pear=(Y-pr)*np.sqrt(W[Y]/(pr*(1-pr)))
dev=np.sign(Y-pr)*np.sqrt(-2*np.where(Y==1,np.log(pr),np.log1p(-pr)))
cook=pear**2*lev/(XX.shape[1]*(1-lev)**2)
diagn=save(pd.DataFrame({'ID':tr,'score':p,'residuo_devianza':dev,'residuo_Pearson_ponderado':pear,'leverage':lev,'Cook_aprox':cook}).sort_values('Cook_aprox',ascending=False),'09_influencia')
keep=np.argsort(cook)[:len(Y)-int(.01*len(Y))]
sw=W[Y].copy(); sw[np.argsort(cook)[-int(.01*len(Y)):]]*=.25
bs,_=logit(XX,Y,sw,start=b)
sen=save(pd.DataFrame([['original',*mets(T,expit(VV@b))],['peso_25pct_para_1pct_influyente_train',*mets(T,expit(VV@bs))]],columns=['ajuste',*metric_cols]),'09_sensibilidad')
save(pd.DataFrame({'termino':['Intercepto',*cols],'beta_original':b,'beta_peso_reducido_1pct':bs,'delta':bs-b}),'09_sensibilidad_coeficientes')
show(vifd,40);show(quad);show(sen)
rng=np.random.default_rng(SEED+3)
by=[np.flatnonzero(Y==i) for i in (0,1)]
bt=np.full((B,len(b)),np.nan); failed=[]
for j in range(B):
    ix=np.concatenate([rng.choice(v,size=len(v),replace=True) for v in by])
    try:
        estimate,_=logit(XX[ix],Y[ix],W[Y[ix]],start=b)
        if not np.isfinite(estimate).all() or np.max(np.abs(estimate))>35: raise RuntimeError('Posible separación')
        bt[j]=estimate
    except (RuntimeError,np.linalg.LinAlgError):
        failed.append(j+1)
valid=np.isfinite(bt).all(1)
assert valid.mean()>.95
save(pd.DataFrame({'replica_no_convergente':failed}),'10_bootstrap_no_convergentes')
names=['Intercepto',*cols]
boot=save(pd.DataFrame(bt,columns=names).assign(replica=np.arange(1,B+1)),'10_remuestras_coeficientes')
bt=bt[valid]
wal=co[co.modelo==chosen].set_index('termino').loc[names]
lo,hi=np.quantile(bt,[.025,.975],axis=0)
bout=save(pd.DataFrame({'termino':names,'beta':b,'bias_boot':bt.mean(0)-b,
 'se_boot':bt.std(0,ddof=1),'beta_boot_li':lo,'beta_boot_ls':hi,
 'beta_wald_li':wal.wald_li.to_numpy(),'beta_wald_ls':wal.wald_ls.to_numpy(),
 'OR':np.exp(b),'OR_boot_li':np.exp(lo),'OR_boot_ls':np.exp(hi),
 'OR_wald_li':wal.OR_wald_li.to_numpy(),'OR_wald_ls':wal.OR_wald_ls.to_numpy(),
 'proporcion_beta_positivo':(bt>0).mean(0),'signo_no_concluyente':(lo<=0)&(hi>=0)}),'10_bootstrap_OR')
save(pd.DataFrame({'variable':NUM,'media_transformada':mu[NUM].values,'DE_transformada':sd[NUM].values}),
     '10_unidades_OR')
show(bout,30)
# %% md
# ## 5 · Visualizaciones y cierre
# Las figuras de diagnóstico y los CSV son reproducibles. ROC resume discriminación sin fijar umbral. Las matrices usan 0,50 en el score ponderado, que no equivale a probabilidad calibrada. Reportamos resultados test solo después de fijar la selección. No validar externamente, ni usar las puntuaciones para decisiones individuales.
# %%
fig,axs=plt.subplots(1,2,figsize=(9.2,3.55),layout='constrained')
for ax,part in zip(axs,['train','test']):
    for c,key in zip(C,SP):
        j=roc[(roc.modelo==key)&(roc.particion==part)]
        a=metrics[(metrics.modelo==key)&(metrics.particion==part)].AUC.iloc[0]
        ax.plot(j.FPR,j.TPR,color=c,label=f'{key} · {a:.3f}',lw=1.7)
    ax.plot([0,1],[0,1],'--',color='0.6',lw=1)
    ax.set(xlabel='Tasa de falsos positivos',ylabel='Sensibilidad',title='Entrenamiento' if part=='train' else 'Prueba')
    ax.legend(loc='lower right',frameon=False)
outfig(fig,'01_ROC')
fig,axs=plt.subplots(2,3,figsize=(8.9,5.1),layout='constrained')
for idx,part in enumerate(['train','test']):
    for j,key in enumerate(SP):
        ax=axs[idx,j]; row=metrics[(metrics.modelo==key)&(metrics.particion==part)].iloc[0]
        m=row[['TN','FP','FN','TP']].to_numpy(int).reshape(2,2)
        ax.imshow(m/m.sum(1,keepdims=True),cmap='Blues',vmin=0,vmax=1)
        for i in range(2):
            for k in range(2):
                ax.text(k,i,str(m[i,k]),ha='center',va='center',weight='bold',color='white' if m[i,k]/m[i].sum()>.55 else '#123447')
        ax.set(xticks=[0,1],yticks=[0,1],title=f'{key} · {part}',xlabel='Predicción',ylabel='Real')
outfig(fig,'02_matrices')
fig, ax=plt.subplots(figsize=(8.7,3.6),layout='constrained')
pp=bout.iloc[1:].reset_index(drop=True)
ax.errorbar(pp.OR,np.arange(len(pp))+.1,xerr=[pp.OR-pp.OR_boot_li,pp.OR_boot_ls-pp.OR],fmt='o',color=C[0],label='Bootstrap percentil')
ax.errorbar(pp.OR,np.arange(len(pp))-.1,xerr=[pp.OR-pp.OR_wald_li,pp.OR_wald_ls-pp.OR],fmt='s',color=C[1],label='Wald robusto')
ax.axvline(1,c='0.55',ls='--'); ax.set(xscale='log',yticks=np.arange(len(pp)),yticklabels=pp.termino,xlabel='Odds ratio (escala log)',title=f'{chosen} · Estabilidad de efectos (IC 95 %)');ax.invert_yaxis();ax.legend(frameon=False)
outfig(fig,'03_OR')
n=len(names)
fig, axs=plt.subplots((n+2)//3,3,figsize=(9.4,2.35*((n+2)//3)),squeeze=False,layout='constrained')
for jj,ax in enumerate(axs.flat):
    if jj>=n:ax.axis('off');continue
    ax.hist(bt[:,jj],bins=28,color=C[0],alpha=.75)
    ax.axvline(b[jj],c=C[1]);ax.axvline(lo[jj],c='0.45',ls='--');ax.axvline(hi[jj],c='0.45',ls='--');ax.set_title(names[jj])
outfig(fig,'04_bootstrap')
fig,axs=plt.subplots(1,2,figsize=(9.2,3.5),layout='constrained')
for ax,t in zip(axs,targets):
    q=pd.concat(imp_ev);q=q[(q.variable==t)&(q.estrategia=='regresion')]
    ax.scatter(q.original_reservado/1000,q.imputado/1000,s=7,alpha=.18,color=C[0])
    low=min(q.original_reservado.min(),q.imputado.min())/1000;high=max(q.original_reservado.max(),q.imputado.max())/1000
    ax.plot([low,high],[low,high],'--',c=C[1]);ax.set(title=t,xlabel='Real oculto · miles NT$',ylabel='Imputado · miles NT$')
outfig(fig,'05_imputacion')
fig,axs=plt.subplots(1,2,figsize=(9.2,3.5),layout='constrained')
axs[0].scatter(p,dev,s=4,alpha=.13,c=C[0]);axs[0].axhline(0,ls='--',c='0.55')
axs[0].set(title='Residuo de devianza',xlabel='Score ponderado',ylabel='Residuo firmado')
ds=diagn.Cook_aprox.to_numpy()[:40];axs[1].plot(np.arange(1,len(ds)+1),ds,'o-',color=C[1],ms=3)
axs[1].set(title='Mayor influencia estimada',xlabel='Rango (40 observaciones)',ylabel='Distancia tipo Cook')
outfig(fig,'06_diagnostico')
fig,axs=plt.subplots(2,2,figsize=(9.1,5.5),layout='constrained')
for i,(name,vals) in enumerate(cache.items()):
    *_,Z,y=vals
    b0=vals[2]; fit=Z@b0;e=y-fit
    ji=np.linspace(0,len(e)-1,min(len(e),2500)).astype(int)
    ax=axs[i,0]; ax.scatter(fit[ji]/1000,e[ji]/1000,s=6,alpha=.18,color=C[i]); ax.axhline(0,ls='--',c='0.5')
    ax.set(title=f'{name} · residuos',xlabel='Ajustado (miles NT$)',ylabel='Residuo (miles NT$)')
    (qx,qy),(slope,intercept,rr)=stats.probplot(e/1000,dist='norm')
    ax=axs[i,1]; ax.scatter(qx[ji],qy[ji],s=5,color=C[i]); ax.plot(qx,slope*qx+intercept,'--',color='.5')
    ax.set(title=f'{name} · Q–Q',xlabel='Cuantil normal',ylabel='Residuo (miles NT$)')
outfig(fig,'07_supuestos_OLS')
fig,ax=plt.subplots(figsize=(8.4,3.45),layout='constrained')
vals=np.arange(len(mc)); bars=ax.bar(vals,mc.prob_ge250*100,color=C[:2],width=.48)
ax.bar_label(bars,labels=[f'{v*100:.2f} %' for v in mc.prob_ge250],padding=4,weight='bold')
ax.set(xticks=vals,xticklabels=['Independencia','Estrés beta-binomial'],ylabel='Frecuencia simulada (%)',
       ylim=(0,31),title='S2 · 250 o más incumplimientos por cada 1.000')
outfig(fig,'08_estres_S2')
for name,desc in [
 ('08_estres_S2','Misma tasa media en los dos supuestos; la dependencia ensancha la cola sin constituir un pronóstico.'),
 ('05_imputacion','La factura concentra más puntos cerca de la diagonal que el límite; la dispersión del límite desaconseja tratar la imputación como un dato exacto.'),
 ('07_supuestos_OLS','Los patrones y las colas de los residuos justifican evaluar por error fuera de muestra, no suponer normalidad u homocedasticidad.'),
 ('01_ROC','Las curvas comparan capacidad de ordenar riesgo; líneas cercanas indican una diferencia pequeña y no evalúan calibración.'),
 ('02_matrices','Los falsos negativos son casos reales no detectados; los falsos positivos equivalen a alertas adicionales a revisar.'),
 ('03_OR','Un intervalo que atraviesa 1 no establece la dirección del efecto al 95 %. Las escalas de predictores se detallan en el CSV.'),
 ('04_bootstrap','Las barras muestran dispersión del estimador; las líneas grises son los percentiles 2,5 y 97,5.'),
 ('06_diagnostico','En una respuesta binaria las bandas de devianza son esperables; el gráfico de influencia guía la comprobación de sensibilidad, no una exclusión automática.')]:
    print(desc); img(name)
summary={'sha256':sha,'n':len(D),'default':int(D.DEFAULT.sum()),'train_n':len(tr),'test_n':len(te),
 'train_pos':int(Y.sum()),'test_pos':int(T.sum()),'pesos':W.tolist(),'seed':SEED,'boot_seed':SEED+3,
 'boot_replicas':B,'boot_validas':int(valid.sum()),'boot_no_convergentes':failed,'final':chosen,'modelos':{k:list(v) for k,v in SP.items()},'umbral':.5,
 'n_test_comun':len(test_common),'n_cook_mayor_4_n':int((cook>4/len(Y)).sum()),
 'n_influencia_sens':int(len(Y)-len(keep)),
 'py':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__}
(R/'11_auditoria.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
