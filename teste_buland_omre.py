"""Inversao bayesiana linearizada (Buland e Omre, SeReMpy.SeismicInversion) no cenario T01."""
import sys, csv, statistics as st
import numpy as np
import bateria as B
import forward_elastico as fe
import prior
from SeReMpy.Inversion import SeismicInversion, RickerWavelet

T = B.POR_CODIGO['T01']
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
Z90 = 1.2815515655446004

res = {k: [] for k in ('rmse', 'cob', 'larg', 'rmse_med')}
for s in range(42, 42 + NS):
    c = B.cenario(T, s)
    cfg, dt, nm = c['cfg'], c['dt'], c['nm']
    Vp, Vs, Rho = fe.desempilha(c['verdadeiro'])
    Vp, Vs, Rho = (np.asarray(x).reshape(-1, 1) for x in (Vp, Vs, Rho))
    tend = [prior.tendencia_suave(x, ordem=cfg.ordem_tendencia, corte=cfg.corte_tendencia).ravel()
            for x in (Vp, Vs, Rho)]
    # a priori como no SeismicInversionDriver: covariancia do log do poco x kernel gaussiano
    L = cfg.comprimento_correlacao * dt
    t = np.arange(nm) * dt
    sig_t = np.exp(-(np.abs(t[:, None] - t[None, :]) / L) ** 2)
    sig0 = np.cov(np.hstack([np.log(Vp), np.log(Vs), np.log(Rho)]).T)
    sigmaprior = np.kron(sig0, sig_t)
    wavelet, _ = RickerWavelet(cfg.freq_wavelet, dt, cfg.amostras_wavelet)
    theta = np.asarray(cfg.angulos)
    TimeSeis = np.asarray(c['Time']).ravel()[:-1]
    mmap, mlp, mup, _ = SeismicInversion(c['d_obs'], TimeSeis, tend[0], tend[1], tend[2],
                                         sigmaprior, c['C_D'], wavelet, theta, 3)
    mu = (np.log(mlp) + np.log(mup)) / 2
    sd = (np.log(mup) - np.log(mlp)) / (2 * 1.96)
    p10, p90, med = np.exp(mu - Z90 * sd), np.exp(mu + Z90 * sd), np.exp(mu)
    verd = [Vp.ravel(), Vs.ravel(), Rho.ravel()]
    r, cb, lg, rm = [], [], [], []
    for i in range(3):
        sl = slice(i * nm, (i + 1) * nm)
        r.append(np.sqrt(np.mean((mmap[sl, 0] - verd[i]) ** 2)))
        rm.append(np.sqrt(np.mean((med[sl, 0] - verd[i]) ** 2)))
        cb.append(np.mean((verd[i] >= p10[sl, 0]) & (verd[i] <= p90[sl, 0])))
        lg.append(np.mean(p90[sl, 0] - p10[sl, 0]))
    res['rmse'].append(r); res['cob'].append(cb); res['larg'].append(lg); res['rmse_med'].append(rm)

m = lambda k: ' / '.join('%.4f' % st.mean(x[i] for x in res[k]) for i in range(3))
print('Buland-Omre (%d sementes)' % NS)
for k in res:
    print('  %-9s %s' % (k, m(k)))

# T01 do CSV para comparar
rows = [r for r in csv.DictReader(open('resultados/bateria/bateria.csv'))
        if r['teste'] == 'T01']
for suf, nome in (('mda', 'ES-MDA'), ('lm', 'iES-LM')):
    for k in ('rmse', 'cob', 'env'):
        print('  %-6s %-5s %s' % (nome, k, ' / '.join('%.4f' % st.mean(float(r['%s_%s_%s' % (k, p, suf)]) for r in rows)
                                                     for p in fe.NOMES_PROPRIEDADES)))
# Wilcoxon pareado do RMSE contra ES-MDA e iES-LM
from scipy.stats import wilcoxon
for suf, nome in (('mda', 'ES-MDA'), ('lm', 'iES-LM')):
    for i, p in enumerate(fe.NOMES_PROPRIEDADES):
        a = [x[i] for x in res['rmse']]
        b = [float(r['rmse_%s_%s' % (p, suf)]) for r in rows][:NS]
        print('  RMSE BO x %s %s p=%.3f' % (nome, p, wilcoxon(a, b).pvalue))
