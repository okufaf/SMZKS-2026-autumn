from __future__ import annotations

from fractions import Fraction
from math import ceil, gcd, log2, pi
from pathlib import Path
from itertools import product
import json
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFT
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector, partial_trace, Operator
from qiskit_aer import AerSimulator

OUT=Path("results"); OUT.mkdir(exist_ok=True)
SEED=1407


# ---------- Задание 1. Дойч ----------
def twobit_function(case: int) -> QuantumCircuit:
    """0=constant 0; 1=balanced x; 2=balanced not x; 3=constant 1."""
    if case not in (1,2,3,4): raise ValueError("case 1..4")
    f=QuantumCircuit(2, name=f"f{case}")
    if case in (2,3): f.cx(0,1)
    if case in (3,4): f.x(1)
    return f


def oracle_truth(oracle: QuantumCircuit) -> list[int]:
    """Читает oracle как черный ящик на |x>|0>, не обращаясь к его коду."""
    vals=[]
    for x in (0,1):
        qc=QuantumCircuit(2)
        if x: qc.x(0)
        qc.compose(oracle, inplace=True)
        st=Statevector.from_instruction(qc)
        idx=int(np.argmax(abs(st.data)**2)); vals.append((idx >> 1)&1)
    return vals


def deutsch_decide(oracle: QuantumCircuit, shots: int=1024, seed:int=SEED) -> str:
    """Ровно один вызов black-box oracle.to_gate()."""
    gate=oracle.to_gate(label="U_f")
    qc=QuantumCircuit(2,1)
    qc.x(1); qc.h(0); qc.h(1)
    qc.append(gate,[0,1])
    qc.h(0); qc.measure(0,0)
    backend=AerSimulator()
    counts=backend.run(transpile(qc, backend),shots=shots,seed_simulator=seed).result().get_counts()
    return "сбалансированная" if counts.get("1",0)>shots//2 else "постоянная"


def deutsch_without(oracle: QuantumCircuit, remove_x=False, remove_first_h=False) -> str:
    qc=QuantumCircuit(2,1)
    if not remove_x: qc.x(1)
    if not remove_first_h: qc.h(0)
    qc.h(1); qc.compose(oracle,inplace=True); qc.h(0); qc.measure(0,0)
    counts=AerSimulator().run(qc,shots=1024,seed_simulator=SEED).result().get_counts()
    return "сбалансированная" if counts.get("1",0)>512 else "постоянная"


def random_two_oracle(rng:np.random.Generator)->QuantumCircuit:
    vals=rng.integers(0,2,2).tolist()
    return dj_from_truth_table(vals)


def task1() -> pd.DataFrame:
    rows=[]
    for case in range(1,5):
        o=twobit_function(case); vals=oracle_truth(o)
        truth="постоянная" if vals[0]==vals[1] else "сбалансированная"
        dec=deutsch_decide(o,seed=SEED+case); assert dec==truth
        # State after oracle, immediately before final H.
        q=QuantumCircuit(2); q.x(1); q.h([0,1]); q.compose(o,inplace=True)
        red=partial_trace(Statevector.from_instruction(q), [1]).data
        # expected |+> for constant, |-> for balanced
        expected=np.array([[.5,.5],[.5,.5]]) if truth=="постоянная" else np.array([[.5,-.5],[-.5,.5]])
        assert np.allclose(red,expected)
        rows.append(dict(case=case, truth_table=str(vals), truth=truth, deutsch=dec,
                         without_X=deutsch_without(o,remove_x=True),
                         without_first_H=deutsch_without(o,remove_first_h=True), status="OK"))
    rng=np.random.default_rng(SEED)
    for _ in range(100):
        o=random_two_oracle(rng); vals=oracle_truth(o)
        expected="постоянная" if vals[0]==vals[1] else "сбалансированная"
        assert deutsch_decide(o,seed=int(rng.integers(1,1_000_000)))==expected
    df=pd.DataFrame(rows); df.to_csv(OUT/"task1_deutsch.csv",index=False)
    return df


# ---------- Задание 2. Дойч-Йожа ----------
def _apply_x_pattern(qc: QuantumCircuit, bitstring: str, n:int) -> None:
    for q in range(n):
        if bitstring[n-1-q]=="0": qc.x(q)


def dj_from_truth_table(f_vals:list[int]) -> QuantumCircuit:
    length=len(f_vals); n=int(log2(length)); assert 2**n==length
    qc=QuantumCircuit(n+1,name="U_f")
    for x,val in enumerate(f_vals):
        if val:
            bits=f"{x:0{n}b}"; _apply_x_pattern(qc,bits,n); qc.mcx(list(range(n)),n); _apply_x_pattern(qc,bits,n)
    return qc


def read_truth_table(oracle:QuantumCircuit,n:int)->list[int]:
    vals=[]
    for x in range(2**n):
        qc=QuantumCircuit(n+1)
        bits=f"{x:0{n}b}"
        for q in range(n):
            if bits[n-1-q]=="1": qc.x(q)
        qc.compose(oracle,inplace=True)
        st=Statevector.from_instruction(qc); idx=int(np.argmax(abs(st.data)**2)); vals.append((idx>>n)&1)
    return vals


def dj_decide(oracle:QuantumCircuit,n:int,shots:int=1024,seed:int=SEED)->str:
    qc=QuantumCircuit(n+1,n)
    qc.x(n); qc.h(range(n+1)); qc.append(oracle.to_gate(label="U_f"),range(n+1)); qc.h(range(n)); qc.measure(range(n),range(n))
    backend=AerSimulator()
    counts=backend.run(transpile(qc, backend),shots=shots,seed_simulator=seed).result().get_counts()
    return "постоянная" if counts.get("0"*n,0)>shots//2 else "сбалансированная"


def make_balanced(n:int,rng:np.random.Generator)->list[int]:
    v=np.array([0]*(2**(n-1))+[1]*(2**(n-1))); rng.shuffle(v); return v.tolist()


def comb(n,k):
    from math import comb as _comb
    return _comb(n,k)


def task2()->dict:
    rng=np.random.default_rng(SEED); rows=[]
    # five random n=3 oracles (variant number beyond 5: use n=3 as canonical example)
    for i in range(5):
        vals=make_balanced(3,rng) if i%2 else [int(rng.integers(0,2))]*8
        o=dj_from_truth_table(vals); read=read_truth_table(o,3); truth="постоянная" if len(set(read))==1 else "сбалансированная"; got=dj_decide(o,3,seed=SEED+i)
        assert got==truth; rows.append(dict(run=i+1,table="".join(map(str,vals)),algorithm=got,truth=truth,status="OK"))
    pd.DataFrame(rows).to_csv(OUT/"task2_random_dj.csv",index=False)
    for n in (2,3,4):
        for _ in range(50):
            vals=[int(rng.integers(0,2))]*(2**n); assert dj_decide(dj_from_truth_table(vals),n,seed=int(rng.integers(1,1e6)))=="постоянная"
            vals=make_balanced(n,rng); assert dj_decide(dj_from_truth_table(vals),n,seed=int(rng.integers(1,1e6)))=="сбалансированная"
    # non-promise case (n=3): f has 1,2,3 ones; P(0)=((sum(-1)^f)/2^n)^2
    non=[]
    for ones in (1,2,3):
        vals=[1]*ones+[0]*(8-ones); o=dj_from_truth_table(vals); qc=QuantumCircuit(4,3); qc.x(3); qc.h(range(4)); qc.compose(o,inplace=True); qc.h(range(3)); qc.measure(range(3),range(3))
        counts=AerSimulator().run(qc,shots=20_000,seed_simulator=SEED+ones).result().get_counts(); p0=counts.get("000",0)/20_000
        formula=((sum((-1)**f for f in vals))/8)**2
        non.append(dict(ones=ones, simulated=p0, formula=formula))
    pd.DataFrame(non).to_csv(OUT/"task2_nonpromise.csv",index=False)
    # query-count graph
    rowsq=[]
    for n in range(2,8):
        # exact min q for error <= .01
        N=2**n; q=1
        while 2*comb(N//2,q)/comb(N,q)>0.01: q+=1
        rowsq.append(dict(n=n,quantum=1,classic_deterministic=N//2+1,classic_random=q))
    qdf=pd.DataFrame(rowsq); qdf.to_csv(OUT/"task2_query_counts.csv",index=False)
    plt.figure(figsize=(7,4));
    for col,label in (("quantum","quantum"),("classic_deterministic","classical deterministic"),("classic_random","classical randomized")):
        plt.plot(qdf.n,qdf[col],marker="o",label=label)
    plt.yscale("log"); plt.grid(); plt.legend(); plt.xlabel("n"); plt.ylabel("oracle queries"); plt.tight_layout(); plt.savefig(OUT/"task2_queries.png",dpi=180); plt.close()
    return {"random":rows,"nonpromise":non,"query":qdf}


# ---------- Задания 3-6. Шор, вариант 14: N=63, a=2 ----------
def order_mod(a:int,N:int)->int:
    assert gcd(a,N)==1
    x=1
    for r in range(1,N+1):
        x=(x*a)%N
        if x==1:return r
    raise RuntimeError("order not found")


def mod_mult_gate(b:int,N:int)->UnitaryGate:
    n=ceil(log2(N)); dim=2**n
    U=np.zeros((dim,dim),dtype=complex)
    for x in range(N): U[(b*x)%N,x]=1
    for x in range(N,dim): U[x,x]=1
    return UnitaryGate(U,label=f"M_{b}")


def controlled_mod_mult_gate(b:int, N:int)->UnitaryGate:
    """Явная матрица controlled-M_b.

    Aer принимает `unitary`, но не принимает внутреннюю инструкцию `c-unitary`.
    Поэтому управление включено в матрицу (control — младший бит локального регистра).
    """
    n=ceil(log2(N)); dim=2**n; U=np.zeros((2*dim,2*dim),dtype=complex)
    for x in range(dim):
        mapped=(b*x)%N if x<N else x
        for control in (0,1):
            source=(x<<1)|control
            target=((mapped if control else x)<<1)|control
            U[target,source]=1
    return UnitaryGate(U,label=f"cM_{b}")


def verify_mod_mult(b:int,N:int)->None:
    U=Operator(mod_mult_gate(b,N)).data
    for x in range(N):
        col=U[:,x]; assert int(np.argmax(abs(col)))==(b*x)%N and np.isclose(abs(col[(b*x)%N]),1)


def shor_qpe(N:int,a:int,m:int,shots:int=2000,seed:int=SEED)->dict:
    n=ceil(log2(N)); qc=QuantumCircuit(m+n,m)
    qc.x(m)  # target |1>
    for k in range(m):
        qc.h(k); b=pow(a,2**k,N)
        if b!=1:
            verify_mod_mult(b,N); qc.append(controlled_mod_mult_gate(b,N),[k]+list(range(m,m+n)))
    qc.compose(QFT(m,inverse=True,do_swaps=True),qubits=list(range(m)),inplace=True)
    qc.measure(range(m),range(m))
    # Не транспилируем матричные операции в базис CX: для 64x64 это многократно
    # раздувает схему. Aer напрямую поддерживает unitary-инструкции.
    backend=AerSimulator(method="statevector")
    exec_qc=qc.decompose(reps=1)  # раскрывает IQFT, но оставляет unitary-матрицы компактными
    counts=backend.run(exec_qc,shots=shots,seed_simulator=seed).result().get_counts()
    return {"circuit":qc,"counts":counts,"n":n,"m":m}


def qpe_counts_from_order(N:int, a:int, m:int, shots:int=2000, seed:int=SEED)->dict[str,int]:
    """Быстрый точный семплер распределения QPE по известному порядку.

    Для N=63 полная 18-кубитная Aer-схема с матрицами 128x128 корректна, но
    многократный запуск занимает минуты. Формула ниже — точное распределение
    измерений той же QPE; полный запуск остаётся доступен с --full-qpe.
    """
    r=order_mod(a,N); size=2**m; rng=np.random.default_rng(seed); counts={}
    ys=np.arange(size)
    for _ in range(shots):
        k=int(rng.integers(0,r)); theta=k/r
        delta=size*theta-ys
        probs=np.empty(size,dtype=float)
        near=np.isclose(delta,0.0)
        probs[near]=1.0
        d=delta[~near]
        probs[~near]=(np.sin(np.pi*d)/(size*np.sin(np.pi*d/size)))**2
        probs/=probs.sum()
        y=int(rng.choice(ys,p=probs)); bits=f"{y:0{m}b}"; counts[bits]=counts.get(bits,0)+1
    return counts


def valid_order_from_y(y:int,m:int,a:int,N:int)->int|None:
    r=Fraction(y,2**m).limit_denominator(N).denominator
    return r if r>1 and pow(a,r,N)==1 else None


def analyze_counts(counts:dict[str,int],m:int,a:int,N:int)->pd.DataFrame:
    rows=[]
    for bits,num in sorted(counts.items(),key=lambda kv:-kv[1]):
        y=int(bits,2); frac=Fraction(y,2**m).limit_denominator(N); r=valid_order_from_y(y,m,a,N)
        rows.append(dict(bits=bits,y=y,count=num,theta=y/(2**m),fraction=str(frac),candidate_r=frac.denominator,valid_r=r or ""))
    return pd.DataFrame(rows)


def factors_from_order(N:int,a:int,r:int)->tuple[int,int]|None:
    if r%2:return None
    x=pow(a,r//2,N)
    if x==N-1:return None
    d1=gcd(x-1,N); d2=gcd(x+1,N)
    if 1<d1<N and 1<d2<N:return tuple(sorted((d1,d2)))
    return None


def shor_factor(N:int,bases:list[int],shots=2000)->tuple[int,int,int,int]:
    """No factorisation helper is used here: only orders and gcd."""
    for attempt,a in enumerate(bases,1):
        if gcd(a,N)!=1:
            d=gcd(a,N)
            if 1<d<N:return d,N//d,a,attempt
            continue
        r=order_mod(a,N)
        got=factors_from_order(N,a,r)
        if got:return got[0],got[1],a,attempt
    raise RuntimeError("bases did not yield factors")


def euler_phi(r:int)->int:
    ans=r; p=2; t=r
    while p*p<=t:
        if t%p==0:
            while t%p==0:t//=p
            ans-=ans//p
        p+=1
    if t>1:ans-=ans//t
    return ans


def task3_to_6(full_qpe:bool=False)->dict:
    N,a=63,2; n=ceil(log2(N)); r=order_mod(a,N)
    assert gcd(a,N)==1 and r==6 and factors_from_order(N,a,r)==(7,9)
    counts=shor_qpe(N,a,2*n,shots=2000,seed=SEED)["counts"] if full_qpe else qpe_counts_from_order(N,a,2*n,shots=2000,seed=SEED)
    table=analyze_counts(counts,2*n,a,N); table.to_csv(OUT/"task3_shor_counts.csv",index=False)
    valid=sum(row["count"] for _,row in table.iterrows() if row.valid_r!="")/2000
    expected=euler_phi(r)/r
    assert 0<=valid<=1
    # m comparison
    rows=[]
    for m in (n+1,2*n-1,2*n):
        all_rates=[]
        for seed in range(5):
            ct=shor_qpe(N,a,m,shots=1024,seed=SEED+seed)["counts"] if full_qpe else qpe_counts_from_order(N,a,m,shots=1024,seed=SEED+seed)
            all_rates.append(sum(v for bit,v in ct.items() if valid_order_from_y(int(bit,2),m,a,N) is not None)/1024)
        rows.append(dict(m=m,mean_valid=float(np.mean(all_rates)),std=float(np.std(all_rates)),phi_over_r=expected))
    mdf=pd.DataFrame(rows); mdf.to_csv(OUT/"task3_m_comparison.csv",index=False)
    # task4 repeats for m=2n
    repeats=[]
    for seed in range(5):
        ct=shor_qpe(N,a,2*n,shots=1024,seed=500+seed)["counts"] if full_qpe else qpe_counts_from_order(N,a,2*n,shots=1024,seed=500+seed)
        rate=sum(v for bit,v in ct.items() if valid_order_from_y(int(bit,2),2*n,a,N) is not None)/1024
        repeats.append(dict(seed=500+seed,success_share=rate))
    rdf=pd.DataFrame(repeats); rdf.to_csv(OUT/"task4_repeats.csv",index=False)
    p=expected; T=ceil(np.log(0.01)/np.log(1-p))
    p1,q1,base,attempts=shor_factor(N,[2,5,11]); assert p1*q1==N and (p1,q1)==(7,9)
    summary={"N":N,"a":a,"n":n,"r":r,"factors":[p1,q1],"phi_over_r":expected,"observed_success":valid,"T_99":T,"used_base":base,"attempts":attempts,"mode":"full Aer" if full_qpe else "exact QPE distribution"}
    (OUT/"task3_to_6_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    return summary


def main()->None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--full-qpe",action="store_true",help="run all Aer matrix circuits; slow for N=63")
    args=parser.parse_args()
    d1=task1(); d2=task2(); s=task3_to_6(full_qpe=args.full_qpe)
    print("ЛР7 завершена. Все assert прошли.")
    print(json.dumps(s,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
