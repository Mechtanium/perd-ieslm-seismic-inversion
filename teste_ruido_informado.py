"""Efeito de informar C_D com escala errada (k * C_D verdadeira) no T01."""
import sys, statistics as st
import numpy as np
import bateria as B
import experimento_elastico as X
import forward_elastico as fe
import metricas as mt

T = B.POR_CODIGO['T01']
KS = [float(a) for a in sys.argv[1].split(',')] if len(sys.argv) > 1 else [0.25, 0.5, 0.64, 1.0, 2.0, 4.0]
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 20

def met(M, verd):
    p = fe.desempilha(M)
    return ([mt.rmse(p[i], verd[i]) for i in range(3)],
            [mt.taxa_cobertura(p[i], verd[i]) for i in range(3)])

for k in KS:
    it, rl, cl, rm, cm, ob = [], [], [], [], [], []
    for s in range(42, 42 + NS):
        c = B.cenario(T, s)
        c['C_D'] = k * c['C_D']
        verd = fe.desempilha(c['verdadeiro'])
        M_mda = X.roda_esmda(c)[0]
        r = X.roda_ieslm(c)
        it.append(len(r.desajuste) - 1)
        ob.append(min(r.desajuste) * k)  # desajuste medido com a C_D verdadeira
        a, b = met(r.conjunto, verd); rl.append(a); cl.append(b)
        a, b = met(M_mda, verd); rm.append(a); cm.append(b)
    mean = lambda L, i: st.mean(x[i] for x in L)
    print('k=%.2f sigma=%.0f%% | iES-LM iter %s Obar(true) %.2f RMSE %.4f %.4f %.4f cob %.2f %.2f %.2f'
          ' | ES-MDA RMSE %.4f %.4f %.4f cob %.2f %.2f %.2f' % (
          k, 100 * np.sqrt(k), sorted(set(it)), st.mean(ob),
          mean(rl, 0), mean(rl, 1), mean(rl, 2), mean(cl, 0), mean(cl, 1), mean(cl, 2),
          mean(rm, 0), mean(rm, 1), mean(rm, 2), mean(cm, 0), mean(cm, 1), mean(cm, 2)), flush=True)
