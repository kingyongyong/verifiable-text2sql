"""论文表 4、表 5、表 6 与 5.2～5.4 节文内数字的计算脚本。

用法：PYTHONIOENCODING=utf-8 python paper_tables.py .
报告目录依次取环境变量 REPORTS、仓库的 results/reports、开发目录的 ../out。读取其中
v12/{ex,dq,nodq,ex_v6ir,ex_olddiag} 与 dq/（开发目录另有 supp/、supp/dq/）的逐条报告：
ex = 标准执行准确率（主指标，exec_only.py 产出）；dq = GROUP BY 校验计入评分；nodq = 再把双引号取值当列引用；
ex_v6ir = IR 路线使用修正前语料；ex_olddiag = B 组使用旧诊断（按 SQL 标准解释双引号）。
统计函数（McNemar、Holm、t 检验、按题 bootstrap）复用 supp_analysis.py。结果写入其中的 v12/paper_tables.json。
"""
import sys,json,re,math,os
from pathlib import Path
from collections import Counter
CODE=Path(sys.argv[1]).resolve(); SC=Path(__file__).parent
sys.path.insert(0,str(CODE)); import supp_analysis as A
OUT=Path(os.environ["REPORTS"]) if os.environ.get("REPORTS") else next((p for p in (CODE/"results/reports",CODE.parent/"out") if p.is_dir()),CODE.parent/"out")
V=OUT/"v12"; S=A.SEEDS
EX=[V/"ex"]; STR=[V/"dq",OUT/"supp/dq",OUT/"dq"]
def load(ds,g,dirs): return {s:A.find(dirs,A.tag(ds,g,s)) for s in S}
EXR={ds:{g:load(ds,g,EX) for g in "ABCDEFG"} for ds in("bird","spider")}
STRR={ds:{g:load(ds,g,STR) for g in "ABCDEFG"} for ds in("bird","spider")}
def keep(ds,D):
    br={i for g in D for r in D[g].values() for i,x in enumerate(r) if x["category"]=="gold_broken"}
    return [i for i in range(len(D["A"][42])) if i not in br]
def acc(r,k): return sum(r[i]["category"]=="ok" for i in k)/len(k)*100
f=lambda v,n=2:f"{v:+.{n}f}".replace("-","−")
def stat(X,Y,k):
    d=[acc(X[s],k)-acc(Y[s],k) for s in S]; m,t,p=A.t_df2(d)
    pq=[sum((X[s][i]["category"]=="ok")-(Y[s][i]["category"]=="ok") for s in S)/3 for i in k]
    mc=[]
    for s in S:
        b=sum(Y[s][i]["category"]=="ok" and X[s][i]["category"]!="ok" for i in k); c=sum(X[s][i]["category"]=="ok" and Y[s][i]["category"]!="ok" for i in k); mc.append((b,c,A.mcnemar(b,c)))
    return dict(d=d,m=m,t=t,p=p,ci=A.boot_ci(pq),mc=mc)
K={ds:keep(ds,EXR[ds]) for ds in EXR}; KS={ds:keep(ds,STRR[ds]) for ds in STRR}
print({d:len(K[d]) for d in K},{d:len(KS[d]) for d in KS})
lab={"A":"SQL","B":"SQL + 修复","F":"SQL + 约束","G":"SQL + 约束 + 修复","C":"IR","D":"IR + L4","E":"IR + L4 + 修复"}
T4=[]
for g in "ABFGCDE":
    c=[f"{g}（{lab[g]}）"]
    for ds in("bird","spider"):
        r=EXR[ds][g]; a=[acc(r[s],K[ds]) for s in S]; m=sum(a)/3; sd=math.sqrt(sum((v-m)**2 for v in a)/2)
        n=Counter(r[s][i]["category"] for s in S for i in K[ds]); N=3*len(K[ds])
        c+= [f"{m:.2f}±{sd:.2f}"]+[f"{n[x]/N*100:.2f}" for x in("col_not_exist","col_wrong_table")]
        print(ds,g,[round(v,2) for v in a],round(m,2),dict(n))
    T4.append("| "+" | ".join(c)+" |")
T5=[];R={}
for ds,nm in(("bird","BIRD"),("spider","Spider")):
    for c in ("EG","DF","EB","CA","DC","FA","ED","BA","GF","GB","DA"): R[ds,c]=stat(EXR[ds][c[0]],EXR[ds][c[1]],K[ds])
    fam=["EG","DF","EB","CA"]; h=A.holm([R[ds,c]["p"] for c in fam])
    for c,ph in zip(fam,h):
        r=R[ds,c]; R[ds,c]["holm"]=ph
        T5.append(f"| {nm} | {c[0]}−{c[1]} | {f(r['m'])} | {'，'.join(f(v) for v in r['d'])} | {'，'.join(('<0.001' if q<.001 else f'{q:.3f}') for *_,q in r['mc'])} | {r['p']:.3f}（{ph:.3f}） | [{f(r['ci'][0])}, {f(r['ci'][1])}] |")
for k,v in R.items(): print(k,f(v['m']),[f(x) for x in v['d']],f"t={v['t']:.2f} p={v['p']:.3f}",[round(x,2) for x in v['ci']],[(b,c,round(q,4)) for b,c,q in v['mc']])
# 敏感性
def line(ds,X,Y,k): r=stat(X,Y,k); return r['m'],r
sens={}
for ds in("bird","spider"):
    for c in("DF","EG"): sens[ds,"base",c]=R[ds,c]["m"]; sens[ds,"gb",c]=line(ds,STRR[ds][c[0]],STRR[ds][c[1]],KS[ds])[0]
ND=[V/"nodq",OUT/"supp",OUT]
nd={g:load("spider",g,ND) for g in "BFG"}; nd["D"]=STRR["spider"]["D"]; nd["E"]=STRR["spider"]["E"]
for c in("DF","EG"): sens["spider","nodq",c]=line("spider",nd[c[0]],nd[c[1]],K["spider"])[0]
# 修正前语料
def v6(ds,g):
    out={}
    for s in S:
        n=A.NAMES[g]; n2=("SP_"+n+("" if s==42 else f"_s{s}")) if ds=="spider" else f"{n}_s{s}"
        out[s]=json.load(open(OUT/"v12/ex_v6ir"/f"report_{n2}.detail.json",encoding="utf-8"))
    return out
old={}
for ds in("bird","spider"):
    for c in("DF","EG"): r=stat(v6(ds,c[0]),EXR[ds][c[1]],K[ds]); sens[ds,"corpus",c]=r["m"]; old[ds,c]=r
for k,v in sens.items(): print(k,round(v,2))
OLDB={s:json.load(open(OUT/"v12/ex_olddiag"/f"report_SP_B_sqlrep{'' if s==42 else f'_s{s}'}.detail.json",encoding="utf-8")) for s in S}
bo=stat(EXR["spider"]["B"],OLDB,K["spider"]); print("B 新诊断−旧诊断 EX",bo['m'],bo['d'],bo['p'])
si={}
for g in "ABCDEFG":
    c=Counter(x["category"] for s in S for x in EXR["spider"][g][s] if x.get("static_category")=="static_invalid"); si[g]=(c["ok"]/sum(c.values())*100,sum(c.values())/3102*100); print("SI",g,si[g],dict(c))
for ds in EXR:
    for a,b in("AB","FG","DE"):
        print(ds,a,b,"改错",sum(x[0] for x in R[ds,b+a]["mc"]),"修正",sum(x[1] for x in R[ds,b+a]["mc"]))
    for c in("ED","BA","GF"): print(ds,"EX-S",c,round(stat(STRR[ds][c[0]],STRR[ds][c[1]],KS[ds])["m"],2))
json.dump({"T4":"\n".join(T4),"T5":"\n".join(T5),"sens":{"|".join(k):v for k,v in sens.items()}},open(OUT/"v12/paper_tables.json","w",encoding="utf-8"),ensure_ascii=False)
print("\n".join(T4)); print("\n".join(T5))
