from __future__ import annotations

from itertools import product
from math import asin, floor, pi, sqrt
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator, Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error


OUT = Path("results")
OUT.mkdir(exist_ok=True)
SEED = 1406


def state_bits(qc: QuantumCircuit) -> list[int]:
    """Возвращает единственное базисное состояние для классической схемы."""
    vec = Statevector.from_instruction(qc)
    idx = int(np.argmax(np.abs(vec.data) ** 2))
    assert np.isclose(abs(vec.data[idx]) ** 2, 1.0), "Ожидалось базисное состояние"
    return [(idx >> i) & 1 for i in range(qc.num_qubits)]


# ---------- Задание 1. Полные сумматоры ----------
def direct_full_adder(qc: QuantumCircuit, a: int, b: int, cin: int, s: int, cout: int) -> None:
    """S=A xor B xor Cin; C=A*B xor A*Cin xor B*Cin (для битов это majority)."""
    qc.cx(a, s)
    qc.cx(b, s)
    qc.cx(cin, s)
    qc.ccx(a, b, cout)
    qc.ccx(a, cin, cout)
    qc.ccx(b, cin, cout)


def half_adder_full(qc: QuantumCircuit, a: int, b: int, cin: int, s: int, cout: int,
                    hsum: int, hcarry: int, carry2: int) -> None:
    """Два полусумматора; hcarry и carry2 взаимоисключающие, поэтому OR=CX."""
    qc.cx(a, hsum)
    qc.cx(b, hsum)
    qc.ccx(a, b, hcarry)
    qc.cx(hsum, s)
    qc.cx(cin, s)
    qc.ccx(hsum, cin, carry2)
    qc.cx(hcarry, cout)
    qc.cx(carry2, cout)


def adder_direct_case(a: int, b: int, cin: int) -> tuple[int, int]:
    qc = QuantumCircuit(5)
    for q, v in enumerate((a, b, cin)):
        if v:
            qc.x(q)
    direct_full_adder(qc, 0, 1, 2, 3, 4)
    z = state_bits(qc)
    return z[3], z[4]


def adder_half_case(a: int, b: int, cin: int) -> tuple[int, int]:
    qc = QuantumCircuit(8)
    for q, v in enumerate((a, b, cin)):
        if v:
            qc.x(q)
    half_adder_full(qc, 0, 1, 2, 3, 4, 5, 6, 7)
    z = state_bits(qc)
    return z[3], z[4]


def expected_adder(a: int, b: int, cin: int) -> tuple[int, int]:
    return ((a ^ b ^ cin), int(a + b + cin >= 2))


def ripple_adder(n: int, a_value: int, b_value: int) -> QuantumCircuit:
    """Цепочка переносов из n полных сумматоров; входы не меняются."""
    # a[0:n], b[n:2n], carry[2n:3n+1], sum[3n+1:4n+2]
    qc = QuantumCircuit(4 * n + 2)
    a0, b0, c0, s0 = 0, n, 2 * n, 3 * n + 1
    for i in range(n):
        if (a_value >> i) & 1:
            qc.x(a0 + i)
        if (b_value >> i) & 1:
            qc.x(b0 + i)
    for i in range(n):
        direct_full_adder(qc, a0 + i, b0 + i, c0 + i, s0 + i, c0 + i + 1)
    qc.cx(c0 + n, s0 + n)
    return qc


def get_ripple_sum(n: int, a: int, b: int) -> int:
    qc = ripple_adder(n, a, b)
    z = state_bits(qc)
    s0 = 3 * n + 1
    return sum(z[s0 + i] << i for i in range(n + 1))


def task1() -> dict:
    # A=1, B=0, X=1 -> S=0,C=1
    qc = QuantumCircuit(5, 2)
    qc.x(0); qc.x(2)
    direct_full_adder(qc, 0, 1, 2, 3, 4)
    no_measure = qc.remove_final_measurements(inplace=False)
    sv = Statevector.from_instruction(no_measure)
    qc.measure(3, 0); qc.measure(4, 1)
    counts = AerSimulator().run(qc, shots=1024, seed_simulator=SEED).result().get_counts()
    assert counts == {"10": 1024}, counts  # c1=C,c0=S

    rows = []
    for a, b, cin in product([0, 1], repeat=3):
        es, ec = expected_adder(a, b, cin)
        ds, dc = adder_direct_case(a, b, cin)
        hs, hc = adder_half_case(a, b, cin)
        assert (ds, dc) == (es, ec)
        assert (hs, hc) == (es, ec)
        rows.append(dict(A=a, B=b, X=cin, S_expected=es, C_expected=ec,
                         S_direct=ds, C_direct=dc, S_half=hs, C_half=hc))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "task1_full_adder_table.csv", index=False)

    resources = []
    for name, q in (("direct", QuantumCircuit(5)), ("two_half_adders", QuantumCircuit(8))):
        if name == "direct":
            direct_full_adder(q, 0, 1, 2, 3, 4)
        else:
            half_adder_full(q, 0, 1, 2, 3, 4, 5, 6, 7)
        ops = q.count_ops()
        resources.append(dict(implementation=name, qubits=q.num_qubits, cx=ops.get("cx", 0),
                              ccx=ops.get("ccx", 0), depth=q.depth()))
    r_df = pd.DataFrame(resources)
    r_df.to_csv(OUT / "task1_resources.csv", index=False)

    depths = []
    for n in (2, 3, 4):
        q = ripple_adder(n, 0, 0)
        ops = q.count_ops()
        depths.append(dict(bits=n, qubits=q.num_qubits, cx=ops.get("cx", 0),
                           ccx=ops.get("ccx", 0), depth=q.depth()))
    for a in range(16):
        for b in range(16):
            assert get_ripple_sum(4, a, b) == a + b
    d_df = pd.DataFrame(depths)
    d_df.to_csv(OUT / "task1_ripple_resources.csv", index=False)
    return {"statevector": [complex(x) for x in sv.data], "counts": counts,
            "table": df, "resources": r_df, "ripple": d_df}


# ---------- Задание 2. Функция варианта 14 ----------
def gate_not(qc: QuantumCircuit, inp: int, out: int) -> None:
    qc.x(out); qc.cx(inp, out)


def gate_and(qc: QuantumCircuit, a: int, b: int, out: int) -> None:
    qc.ccx(a, b, out)


def gate_and3(qc: QuantumCircuit, a: int, b: int, c: int, out: int) -> None:
    qc.mcx([a, b, c], out)


def gate_or(qc: QuantumCircuit, a: int, b: int, out: int) -> None:
    qc.cx(a, out); qc.cx(b, out); qc.ccx(a, b, out)


def gate_xor(qc: QuantumCircuit, a: int, b: int, out: int) -> None:
    qc.cx(a, out); qc.cx(b, out)


def gate_nand(qc: QuantumCircuit, a: int, b: int, out: int) -> None:
    gate_not(qc, a, out); qc.ccx(a, b, out)  # out=not(a) xor ab = not(ab)


def gate_nor(qc: QuantumCircuit, a: int, b: int, out: int) -> None:
    gate_not(qc, a, out); qc.cx(b, out); qc.ccx(a, b, out)


def gate_maj(qc: QuantumCircuit, a: int, b: int, c: int, out: int) -> None:
    qc.ccx(a, b, out); qc.ccx(a, c, out); qc.ccx(b, c, out)


def f14_classic(a: int, b: int, c: int, d: int, e: int) -> int:
    return int((not (a and e)) or (b and c and d))


def f14_base(a: int, b: int, c: int, d: int, e: int) -> QuantumCircuit:
    """Базовый вариант: вычисление -> копирование результата -> uncompute."""
    # inputs 0..4; work: ae=5, notae=6, bcd=7, work_f=8; result=9
    qc = QuantumCircuit(10)
    for q, v in enumerate((a, b, c, d, e)):
        if v: qc.x(q)
    work = QuantumCircuit(10)
    gate_and(work, 0, 4, 5)
    gate_not(work, 5, 6)
    gate_and3(work, 1, 2, 3, 7)
    gate_or(work, 6, 7, 8)
    qc.compose(work, inplace=True)
    qc.cx(8, 9)
    qc.compose(work.inverse(), inplace=True)
    return qc


def f14_optimized(a: int, b: int, c: int, d: int, e: int) -> QuantumCircuit:
    """F=0 при A=E=1 и B*C*D=0; один рабочий кубит вместо четырёх."""
    # inputs 0..4; ancilla t=B*C*D is 5; output is 6
    qc = QuantumCircuit(7)
    for q, v in enumerate((a, b, c, d, e)):
        if v: qc.x(q)
    qc.mcx([1, 2, 3], 5)      # t = B*C*D
    qc.x(6)                    # F initially 1
    qc.x(5)                    # control on NOT(B*C*D)
    qc.mcx([0, 4, 5], 6)       # toggle only if A=E=1 and t=0
    qc.x(5)
    qc.mcx([1, 2, 3], 5)      # clean ancilla
    return qc


def read_result(qc: QuantumCircuit, result_qubit: int, inputs: int = 5) -> tuple[int, list[int]]:
    z = state_bits(qc)
    return z[result_qubit], z[inputs:result_qubit]


def measure_circuit(qc: QuantumCircuit, output: int, shots: int = 512, noise_model=None, seed: int = SEED) -> float:
    m = QuantumCircuit(qc.num_qubits, 1)
    m.compose(qc, inplace=True)
    m.measure(output, 0)
    res = AerSimulator(noise_model=noise_model).run(m, shots=shots, seed_simulator=seed).result().get_counts()
    return res.get("1", 0) / shots


def task2_and_3() -> dict:
    rows = []
    for bits in product([0, 1], repeat=5):
        exp = f14_classic(*bits)
        qb = f14_base(*bits)
        qo = f14_optimized(*bits)
        got_b, anc_b = read_result(qb, 9)
        got_o, anc_o = read_result(qo, 6)
        assert got_b == exp and got_o == exp
        assert all(v == 0 for v in anc_b), f"ancilla not cleaned for {bits}: {anc_b}"
        rows.append(dict(A=bits[0],B=bits[1],C=bits[2],D=bits[3],E=bits[4],
                         classical=exp, base=got_b, optimized=got_o, status="OK"))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "task2_truth_table.csv", index=False)

    base0, opt0 = f14_base(0,0,0,0,0), f14_optimized(0,0,0,0,0)
    res = []
    for name, qc in (("base",base0),("optimized",opt0)):
        tqc = transpile(qc, basis_gates=["u", "cx"], optimization_level=1)
        ops, tops = qc.count_ops(), tqc.count_ops()
        res.append(dict(version=name, qubits=qc.num_qubits, logical_cx=ops.get("cx",0),
                        logical_ccx=ops.get("ccx",0), logical_depth=qc.depth(),
                        transpiled_cx=tops.get("cx",0), transpiled_depth=tqc.depth()))
    resources = pd.DataFrame(res)
    resources.to_csv(OUT / "task2_resources.csv", index=False)

    p1 = 0.001
    noise_rows = []
    for p2 in (0.0, 0.001, 0.005, 0.01, 0.02):
        nm = NoiseModel()
        nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["u"])
        if p2:
            nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
        correct_probability = 0.0
        for number, bits in enumerate(product([0,1], repeat=5)):
            qc = f14_optimized(*bits)
            tqc = transpile(qc, basis_gates=["u", "cx"], optimization_level=1)
            prob_one = measure_circuit(tqc, 6, shots=512, noise_model=nm, seed=SEED+number)
            expected = f14_classic(*bits)
            correct_probability += prob_one if expected else (1.0-prob_one)
        # Средняя вероятность правильного одиночного измерения по всем 32 входам.
        # В отличие от проверки большинства, эта метрика действительно показывает
        # накопление ошибок при возрастании p2.
        noise_rows.append(dict(p2=p2, correct_share=correct_probability/32))
    noise = pd.DataFrame(noise_rows)
    noise.to_csv(OUT / "task3_noise.csv", index=False)
    plt.figure(figsize=(7,4)); plt.plot(noise.p2, noise.correct_share, marker="o")
    plt.xlabel("p2: depolarizing error on CX"); plt.ylabel("share of correct truth-table outputs")
    plt.ylim(0,1.05); plt.grid(); plt.tight_layout(); plt.savefig(OUT / "task3_noise.png", dpi=180); plt.close()
    return {"truth":table, "resources":resources, "noise":noise}


# ---------- Задания 4-7. Гровер ----------
def _phase_mark(qc: QuantumCircuit, marked: str) -> None:
    n = len(marked)
    zeroes = [i for i in range(n) if marked[n - 1 - i] == "0"]
    for i in zeroes: qc.x(i)
    if n == 1:
        qc.z(0)
    else:
        qc.h(n-1); qc.mcx(list(range(n-1)), n-1); qc.h(n-1)
    for i in zeroes: qc.x(i)


def build_oracle(n: int, marked: str) -> QuantumCircuit:
    assert len(marked) == n and set(marked) <= {"0","1"}
    qc = QuantumCircuit(n, name=f"oracle_{marked}")
    _phase_mark(qc, marked)
    return qc


def build_multi_oracle(n: int, marked: list[str]) -> QuantumCircuit:
    qc = QuantumCircuit(n, name="multi_oracle")
    for w in marked: _phase_mark(qc, w)
    return qc


def build_diffuser(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n, name="diffuser")
    qc.h(range(n)); qc.x(range(n))
    if n == 1: qc.z(0)
    else:
        qc.h(n-1); qc.mcx(list(range(n-1)), n-1); qc.h(n-1)
    qc.x(range(n)); qc.h(range(n))
    return qc


def grover_circuit(n: int, marked: list[str], iterations: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(range(n))
    oracle = build_multi_oracle(n, marked)
    diffuser = build_diffuser(n)
    for _ in range(iterations):
        qc.compose(oracle, inplace=True); qc.compose(diffuser, inplace=True)
    return qc


def grover_probability(n: int, marked: list[str], k: int) -> float:
    vec = Statevector.from_instruction(grover_circuit(n, marked, k))
    return float(sum(abs(vec.data[int(w,2)])**2 for w in marked))


def grover_sample_probability(n: int, marked: list[str], k: int, shots=1024, seed=SEED) -> float:
    qc = grover_circuit(n, marked, k)
    qc.measure_all()
    counts = AerSimulator().run(qc,shots=shots,seed_simulator=seed).result().get_counts()
    return sum(counts.get(w,0) for w in marked)/shots


def task4_to_7() -> dict:
    # 4. matrix and formula checks
    for n in range(2,6):
        for x in range(2**n):
            w=f"{x:0{n}b}"; diag=np.diag(Operator(build_oracle(n,w)).data)
            for j,val in enumerate(diag): assert np.isclose(val, -1 if j==x else 1)
        d=Operator(build_diffuser(n)).data; s=np.ones(2**n)/sqrt(2**n); ideal=2*np.outer(s,s)-np.eye(2**n)
        assert np.allclose(d, ideal) or np.allclose(d, -ideal)
    theta=asin(1/sqrt(8))
    for k in (1,2): assert np.isclose(grover_probability(3,["101"],k), np.sin((2*k+1)*theta)**2)

    # 5: assigned marked state
    w="1010011"; n=7; ks=list(range(16)); th=asin(1/sqrt(2**n))
    rows=[]
    for k in ks:
        rows.append(dict(k=k, exact=grover_probability(n,[w],k),
                         sampled=grover_sample_probability(n,[w],k,1024,SEED+k),
                         theory=float(np.sin((2*k+1)*th)**2)))
    p5=pd.DataFrame(rows); p5.to_csv(OUT/"task5_grover_1010011.csv",index=False)
    plt.figure(figsize=(8,4)); plt.plot(p5.k,p5.exact,"o-",label="exact"); plt.plot(p5.k,p5.sampled,"s--",label="1024 shots"); plt.plot(p5.k,p5.theory,":",label="theory"); plt.legend(); plt.grid(); plt.xlabel("iterations k"); plt.ylabel("P(marked)"); plt.tight_layout(); plt.savefig(OUT/"task5_grover.png",dpi=180); plt.close()

    # number of shots reliability
    exact_best=int(p5.loc[p5.exact.idxmax(),"k"])
    reliability=[]
    for shots in (16,64,256,1024):
        match=0
        for seed in range(20):
            vals=[grover_sample_probability(n,[w],k,shots,1000+seed*31+k) for k in ks]
            match += int(int(np.argmax(vals))==exact_best)
        reliability.append(dict(shots=shots, share=match/20))
    reliability=pd.DataFrame(reliability); reliability.to_csv(OUT/"task5_reliability.csv",index=False)

    # 6: several marked states
    rng=np.random.default_rng(SEED); allw=[f"{x:06b}" for x in range(64)]; rows6=[]
    for m in (1,2,3,4,8):
        marked=list(rng.choice(allw,size=m,replace=False)); probs=[grover_probability(6,marked,k) for k in ks]
        first=next(k for k in range(1,15) if probs[k]>=probs[k-1] and probs[k]>=probs[k+1])
        rows6.append(dict(M=m, marked=" ".join(marked), k_theory=floor(pi/4*sqrt(64/m)), k_first=first, p_first=probs[first], k_global=int(np.argmax(probs)), p_global=max(probs)))
    for m in (32,48):
        marked=list(rng.choice(allw,size=m,replace=False)); probs=[grover_probability(6,marked,k) for k in ks]
        rows6.append(dict(M=m, marked="(random set)", k_theory=floor(pi/4*sqrt(64/m)), k_first=int(np.argmax(probs)), p_first=max(probs), k_global=int(np.argmax(probs)), p_global=max(probs)))
    p6=pd.DataFrame(rows6); p6.to_csv(OUT/"task6_multiple_solutions.csv",index=False)

    # 7: assigned v14 state
    w14="010101"; n14=6
    rows14=[]
    for k in ks:
        rows14.append(dict(k=k, exact=grover_probability(n14,[w14],k), sampled=grover_sample_probability(n14,[w14],k,1024,SEED+400+k)))
    p7=pd.DataFrame(rows14); p7.to_csv(OUT/"task7_variant14.csv",index=False)
    plt.figure(figsize=(8,4)); plt.plot(p7.k,p7.exact,"o-",label="exact"); plt.plot(p7.k,p7.sampled,"s--",label="1024 shots"); plt.legend(); plt.grid(); plt.xlabel("iterations k"); plt.ylabel("P(|010101>)"); plt.tight_layout(); plt.savefig(OUT/"task7_variant14.png",dpi=180); plt.close()
    # Required noise experiment for variant 1 base N=32
    return {"task5":p5,"reliability":reliability,"task6":p6,"task7":p7,
            "task5_best": exact_best}


def main() -> None:
    r1=task1(); r23=task2_and_3(); rg=task4_to_7()
    summary={"variant":14,"task1_counts":r1["counts"],"task3":r23["noise"].to_dict("records"),
             "task5_exact_best":rg["task5_best"],"task7_best":int(rg["task7"].loc[rg["task7"].exact.idxmax(),"k"])}
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print("ЛР6 завершена: все assert прошли; файлы сохранены в results/.")


if __name__ == "__main__":
    main()
