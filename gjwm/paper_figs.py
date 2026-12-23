"""Figures, tables and numbers for the paper, computed from saved results.

usage: python -m gjwm.paper_figs RESULTS_DIR OUT_DIR
Writes OUT_DIR/figures/*.pdf, OUT_DIR/tables/*.tex and OUT_DIR/numbers.tex
(LaTeX macros so that every number in the text comes from the results).
"""
import glob
import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

# validated categorical palette (fixed order; identity also carried by marker / line style and labels)
C = dict(sig='#257de0', rec8='#f47230', ema='#00b894', rec4='#f2a600', hyb='#ee7fac', grey='#8a8a8a', ink='#191919', ink2='#666666')
MK = dict(sig='o', rec8='s', ema='^', rec4='D', hyb='v')

plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'axes.linewidth': 0.6, 'xtick.color': '#666666', 'ytick.color': '#666666',
                     'axes.labelcolor': '#191919', 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5,
                     'lines.linewidth': 1.6, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans', 'legend.frameon': False})

NUM = {}


def num(key, v, fmt='{:.2f}'):
    NUM[key] = fmt.format(v) if not isinstance(v, str) else v


def save(fig, out, name):
    os.makedirs(os.path.join(out, 'figures'), exist_ok=True)
    fig.savefig(os.path.join(out, 'figures', name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(out, 'figures', name + '.png'), bbox_inches='tight', dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
def fig_theory(res_dir, out):
    T = pd.DataFrame(json.load(open(os.path.join(res_dir, 'linear_theory.json'))))
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 3.9), sharex=True, sharey=True)
    for j, k in enumerate((2, 4)):
        t = T[T.k == k].sort_values('rho_nu')
        for i, what in enumerate(('nuis', 'state')):
            ax = axs[i, j]
            ax.plot(t.rho_nu, t['jepa_exact_%s_r2' % what], color=C['sig'], label='whitened JEPA (exact)')
            ax.plot(t.rho_nu, t['jepa_sgd_l1_%s_r2' % what], ls='none', marker='o', ms=5, mfc='none', mec=C['sig'], mew=1.0, label=r'SIGReg JEPA, $\lambda=1$')
            ax.plot(t.rho_nu, t['jepa_sgd_l10_%s_r2' % what], ls='none', marker='x', ms=5, color=C['sig'], label=r'SIGReg JEPA, $\lambda=10$')
            ax.plot(t.rho_nu, t['pca_%s_r2' % what], color=C['rec8'], ls='--', label='principal components')
            ax.axvline(np.sqrt(t.pi_state.mean()), color=C['grey'], ls=':', lw=1)
            ax.set_ylim(-0.04, 1.06)
            if i == 0:
                ax.set_title('$k=%d$ latent dimensions' % k)
            if i == 1:
                ax.set_xlabel(r'nuisance AR(1) coefficient $\rho_\nu$')
        axs[0, 0].set_ylabel(r'nuisance $R^2$ from code')
        axs[1, 0].set_ylabel(r'state $R^2$ from code')
    axs[0, 1].legend(loc='upper left', bbox_to_anchor=(1.0, 1.0))
    save(fig, out, 'fig_theory')


# ----------------------------------------------------------------------------
# helpers over the tidy tables
# ----------------------------------------------------------------------------
def load_tables(res):
    R = pd.read_csv(os.path.join(res, 'runs.csv'), low_memory=False)
    L = pd.read_csv(os.path.join(res, 'roll.csv'), low_memory=False)
    for D in (R, L):
        D['idw'] = D['idw'].fillna(0.0)
    return R, L


def roll_metric(L, exp, labels=None, ev='er20', hz=8, col='eff_r2', by=('label',), extra=None):
    l = L[(L['exp'].isin(exp if isinstance(exp, (list, tuple)) else [exp])) & (L['eval'] == ev) & (L.hz == hz)]
    if extra is not None:
        l = extra(l)
    if labels is not None:
        l = l[l.label.isin(labels)]
    return l.groupby(list(by))[col].agg(['mean', 'std', 'count'])


def ms(x, d=2):
    return ('%%.%df\\,$\\pm$\\,%%.%df' % (d, d)) % (x['mean'], x['std'] if x['count'] > 1 else 0)


NICE = {
    'jepa_l10_H4': 'JEPA, SIGReg ($\\lambda{=}10$)',
    'jepa_l10_H8': 'JEPA, SIGReg ($\\lambda{=}10$, $H{=}8$)',
    'jepa_l1_H4': 'JEPA, SIGReg ($\\lambda{=}1$)',
    'jepa_ema_l0_e0.99_H4': 'JEPA, EMA target',
    'jepa_l10_H4_id1': 'JEPA, SIGReg + inv.\\ dyn.',
    'jepa_ema_l0_e0.99_H4_id1': 'JEPA, EMA + inv.\\ dyn.',
    'hybrid_l10_H4': 'Hybrid (SIGReg + recon.)',
    'jepa_free_l10_H4': 'JEPA without actions',
    'jepa_l10_H4_nograph': 'JEPA, no graph',
    'recon_H4': 'Reconstruction ($H{=}4$)',
    'recon_H8': 'Reconstruction ($H{=}8$)',
    'recon_H8_nograph': 'Reconstruction ($H{=}8$), no graph',
    'cswm_H1': 'C-SWM (batch negatives)',
    'cswm_H4': 'C-SWM, $H{=}4$ (batch negatives)',
    'cswm_tn_H1': 'C-SWM (same-trajectory negatives)',
    'cswm_tn_H4': 'C-SWM, $H{=}4$ (same-trajectory neg.)',
    'dojepa_l10_H4': 'Do-JEPA effect loss$^\\dagger$',
    'latsup_H4': 'State-supervised$^\\dagger$',
    'hybrid_l10_H4_id1': 'Hybrid + inv.\\ dyn.',
    'jepa_l1_H4_id1': 'JEPA, SIGReg ($\\lambda{=}1$) + inv.\\ dyn.',
    'oracle': 'Oracle simulator (planning only)',
    'random': 'Random actions (planning only)',
}

# ----------------------------------------------------------------------------
# main comparison (tuned width, 10 seeds)
# ----------------------------------------------------------------------------
MAIN_BLOCKS = [['recon_H4', 'recon_H8', 'hybrid_l10_H4', 'jepa_l1_H4', 'jepa_l10_H4', 'jepa_l10_H8', 'jepa_ema_l0_e0.99_H4',
                'jepa_l10_H4_id1', 'jepa_ema_l0_e0.99_H4_id1'],
               ['cswm_H1', 'cswm_tn_H1', 'dojepa_l10_H4', 'latsup_H4'],
               ['jepa_free_l10_H4', 'jepa_l10_H4_nograph', 'recon_H8_nograph'], ['oracle', 'random']]
MAIN_ROWS = [x for b in MAIN_BLOCKS for x in b]
STYLE = {'recon_H8': ('rec8', '-', 'Reconstruction ($H$=8)', 's', False), 'recon_H4': ('rec4', '--', 'Reconstruction ($H$=4)', 'D', False),
         'jepa_l10_H4': ('sig', '-', 'JEPA, SIGReg', 'o', False), 'jepa_ema_l0_e0.99_H4': ('ema', '-', 'JEPA, EMA', '^', False),
         'jepa_l10_H4_id1': ('sig', ':', 'JEPA, SIGReg + ID', 'D', True), 'jepa_ema_l0_e0.99_H4_id1': ('ema', ':', 'JEPA, EMA + ID', 'D', True),
         'hybrid_l10_H4': ('hyb', '-', 'Hybrid', 'v', False), 'jepa_l10_H4_nograph': ('grey', '-', 'JEPA, no graph', 'o', False),
         'cswm_tn_H1': ('ink', '-', 'C-SWM, same-traj. negatives', 'P', True)}


def mkw(lab, ms_=3.5):
    c, ls_, name, mk, hollow = STYLE[lab]
    d = dict(color=C[c], ls=ls_, marker=mk, ms=ms_, label=name)
    if hollow:
        d.update(mfc='white', mec=C[c], mew=1.0)
    return d


def main_tables(R, L, out, exps=('E0_tuned', 'E9_main_tuned', 'E13_main_tuned'), tag='tuned'):
    rows = []
    Rm = R[R.exp.isin(exps)]
    for lab in MAIN_ROWS:
        r = Rm[Rm.label == lab]
        if len(r) == 0:
            continue
        cells = [NICE[lab], '%d' % r.seed.nunique()]
        for ev, hz in (('er20', 2), ('er20', 8), ('er100', 8), ('lesmis', 8)):
            x = roll_metric(L, list(exps), [lab], ev=ev, hz=hz)
            cells.append(ms(x.iloc[0]) if len(x) else '--')
        x = roll_metric(L, list(exps), [lab], ev='er20', hz=8, col='state_r2')
        cells.append(ms(x.iloc[0]) if len(x) else '--')
        pe = r.plan_model_err_med
        cells.append('%.2f\\,$\\pm$\\,%.2f' % (pe.mean(), pe.std()))
        su = r.plan_model_succ
        cells.append('%.2f' % su.mean())
        rows.append(cells)
        key = lab.replace('_', '').replace('.', '')
        for c, (ev, hz) in zip(cells[2:6], (('er20', 2), ('er20', 8), ('er100', 8), ('lesmis', 8))):
            pass
    os.makedirs(os.path.join(out, 'tables'), exist_ok=True)
    with open(os.path.join(out, 'tables', 'tab_main_%s.tex' % tag), 'w') as f:
        ends = {NICE[b[-1]] for b in MAIN_BLOCKS[:-1]}
        present = [c[0] for c in rows]
        for i, c in enumerate(rows):
            f.write(' & '.join(c) + ' \\\\\n')
            if c[0] in ends or (i + 1 < len(rows) and any(rows[i + 1][0] == NICE[b[0]] for b in MAIN_BLOCKS[1:]) and c[0] not in ends):
                f.write('\\midrule\n')
    return rows


def fig_main(R, L, out, exps=('E0_tuned', 'E9_main_tuned')):
    labs = ['recon_H8', 'recon_H4', 'hybrid_l10_H4', 'jepa_l10_H4', 'jepa_ema_l0_e0.99_H4', 'jepa_l10_H4_id1', 'jepa_ema_l0_e0.99_H4_id1']
    l = L[L.exp.isin(exps) & (L['eval'] == 'er20') & L.label.isin(labs)]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.25]))
    for lab in labs:
        g = l[l.label == lab].groupby('hz')
        for ax, col in ((axs[0], 'eff_r2'), (axs[1], 'state_r2')):
            m = g[col].mean()
            ax.plot(m.index, m.values, **mkw(lab))
    for ax, t in ((axs[0], 'a  effect accuracy'), (axs[1], 'b  state accuracy')):
        ax.axvline(4, color=C['grey'], ls=':', lw=0.8)
        ax.set_xticks([2, 3, 5, 8])
        ax.set_xlabel('rollout length $h$ (steps)')
        ax.set_title(t, loc='left')
    axs[0].set_ylim(0.5, 1.0)
    axs[1].set_ylim(-0.2, 1.0)
    axs[0].set_ylabel('$R^2$')
    # planning per seed
    ax = axs[2]
    Rm = R[R.exp.isin(exps)]
    order = labs + ['oracle']
    for i, lab in enumerate(order):
        r = Rm[Rm.label == lab].plan_model_err_med.values
        jit = (np.arange(len(r)) - len(r) / 2) * 0.03
        if lab in STYLE:
            c, _, _, mk, hollow = STYLE[lab]
        else:
            c, mk, hollow = 'grey', 'o', False
        if hollow:
            ax.scatter(np.full(len(r), i) + jit, r, s=10, facecolors='white', edgecolors=C[c], marker=mk, lw=0.8)
        else:
            ax.scatter(np.full(len(r), i) + jit, r, s=9, color=C[c], marker=mk, lw=0, alpha=0.8)
        ax.hlines(r.mean(), i - 0.3, i + 0.3, color=C['ink'], lw=1.2)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([STYLE[l_][2] if l_ in STYLE else 'oracle' for l_ in order], rotation=50, ha='right', fontsize=6.5)
    ax.set_ylabel('planning error (lower is better)')
    ax.set_title('c  latent planning', loc='left')
    ax.set_ylim(0.1, 0.6)
    h, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h, l_, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 0.98), fontsize=6.5, handlelength=2.4)
    fig.tight_layout(w_pad=1.0)
    save(fig, out, 'fig_main')


def fig_transfer(R, L, out, exps=('E0_tuned', 'E9_main_tuned')):
    labs = ['recon_H8', 'jepa_l10_H4', 'jepa_ema_l0_e0.99_H4', 'jepa_ema_l0_e0.99_H4_id1', 'jepa_l10_H4_nograph']
    evs = ['er20', 'er50', 'er100', 'ba', 'ws', 'sbm', 'karate', 'lesmis']
    names = ['ER 20', 'ER 50', 'ER 100', 'BA 20', 'WS 20', 'SBM 20', 'karate (34)', 'Les Mis (77)']
    l = L[L.exp.isin(exps) & (L.hz == 8) & L.label.isin(labs)]
    fig, ax = plt.subplots(figsize=(6.6, 2.2))
    w = 0.16
    for j, lab in enumerate(labs):
        m = l[l.label == lab].groupby('eval').eff_r2.mean().reindex(evs)
        sd = l[l.label == lab].groupby('eval').eff_r2.std().reindex(evs)
        x = np.arange(len(evs)) + (j - len(labs) / 2 + 0.5) * w
        kw = mkw(lab, 4)
        kw.pop('ls')
        ax.errorbar(x, m.values, yerr=sd.values, ls='none', lw=0.8, capsize=0, **kw)
    ax.set_xticks(range(len(evs)))
    ax.set_xticklabels(names)
    ax.axvline(0.5, color=C['grey'], lw=0.6, ls=':')
    ax.set_ylabel('effect accuracy, $h=8$')
    ax.set_ylim(-0.15, 1.02)
    ax.legend(ncol=5, loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=6.5)
    save(fig, out, 'fig_transfer')

# ----------------------------------------------------------------------------
# nuisance dose-response
# ----------------------------------------------------------------------------
NUIS_EXPS = ['E2_nuis', 'E6_fixed', 'E8_remedy', 'E9_nuis', 'E9_abl']
NUIS_LABS = ['recon_H8', 'recon_H4', 'hybrid_l10_H4', 'jepa_l10_H4', 'jepa_ema_l0_e0.99_H4', 'jepa_l10_H4_id1', 'jepa_ema_l0_e0.99_H4_id1']


def nuis_frame(R):
    r = R[R.exp.isin(NUIS_EXPS) & R.label.isin(NUIS_LABS) & (R.nuis_d == 4) & (R.mix == False) & (R.fam == 'A') & (R.h == 48) & (R.dz == 16)].copy()
    # clean runs of E8/E9 are also "clean" points
    r.loc[r.nuis == 0, 'rho'] = -1
    return r


def fig_nuis(R, out):
    r = nuis_frame(R)
    rhos = [0.0, 0.5, 0.9, 0.99, 1.0]
    clean = r[r.nuis == 0].groupby('label')
    fig, axs = plt.subplots(2, len(rhos), figsize=(7.2, 3.6), sharey='row', sharex=True)
    for j, rho in enumerate(rhos):
        t = r[(r.rho == rho)]
        for lab in NUIS_LABS:
            g = t[t.label == lab].groupby('nuis')
            for i, col in enumerate(('plan_model_err_med', 'nuis_r2_ho')):
                m = g[col].mean()
                if col == 'plan_model_err_med' and lab in clean.groups:
                    m = pd.concat([pd.Series({0.0: clean.get_group(lab)[col].mean()}), m]).sort_index()
                if len(m) == 0:
                    continue
                axs[i, j].plot(m.index, m.values, **mkw(lab, 3.2))
        axs[0, j].set_title(r'$\rho_\nu=%g$' % rho + (' (fixed)' if rho == 1.0 else ' (white)' if rho == 0 else ''))
        axs[1, j].set_xlabel(r'nuisance std $\sigma_\nu$')
        axs[0, j].axhline(0.176, color=C['grey'], ls=':', lw=0.8)
        axs[1, j].set_xticks([0, 1, 2, 4])
    axs[0, 0].set_ylabel('planning error')
    axs[1, 0].set_ylabel(r'nuisance $R^2$ in latent')
    axs[0, 0].set_ylim(0.1, 1.6)
    axs[1, 0].set_ylim(-0.05, 1.05)
    h, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=6.5)
    fig.tight_layout()
    save(fig, out, 'fig_nuis')


def nuis_table(R, L, out):
    r = nuis_frame(R)
    l = L[L.exp.isin(NUIS_EXPS) & L.label.isin(NUIS_LABS) & (L['eval'] == 'er20') & (L.nuis_d == 4) & (L.mix == False) & (L.fam == 'A') & (L.h == 48) & (L.dz == 16)]
    rows = []
    for (sig, rho) in [(0.0, 0.0), (2.0, 0.0), (2.0, 0.9), (2.0, 1.0), (4.0, 0.0), (4.0, 0.99)]:
        for lab in NUIS_LABS:
            rr = r[(r.label == lab) & (r.nuis == sig) & ((r.rho == rho) | (sig == 0))]
            ll = l[(l.label == lab) & (l.nuis == sig) & ((l.rho == rho) | (sig == 0))]
            if len(rr) == 0:
                continue
            e2 = ll[ll.hz == 2].eff_r2
            e8 = ll[ll.hz == 8].eff_r2
            rows.append(dict(sig=sig, rho=rho, label=lab, n=rr.seed.nunique(), eff2=e2.mean(), eff8=e8.mean(), eff8_sd=e8.std(),
                             plan=rr.plan_model_err_med.mean(), plan_sd=rr.plan_model_err_med.std(),
                             ctrl=rr.plan_ctrl_err_med.mean() if 'plan_ctrl_err_med' in rr else np.nan,
                             probe=rr.plan_probe_err_med.mean(), nuis=rr.nuis_r2_ho.mean(), sens=rr.lf_act_sens.mean() if 'lf_act_sens' in rr else np.nan))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(out, 'tables', 'nuis_summary.csv'), index=False)
    return T

# ----------------------------------------------------------------------------
# collapse regulariser (E3) and latent width (E7)
# ----------------------------------------------------------------------------
def fig_reg(R, L, out):
    r = R[(R.exp == 'E3_reg') & (R.fam == 'A')]
    l = L[(L.exp == 'E3_reg') & (L.fam == 'A') & (L['eval'] == 'er20') & (L.hz == 8)]
    lams = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
    settings = [('clean', 0.0, 0.0, '-'), ('white nuisance', 2.0, 0.0, '--'), ('slow nuisance', 2.0, 0.9, ':')]
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 12, hspace=0.75, wspace=2.2)
    top = [fig.add_subplot(gs[0, 4 * i:4 * i + 4]) for i in range(3)]
    bot = [fig.add_subplot(gs[1, 3 * i:3 * i + 3]) for i in range(4)]
    xs = np.arange(len(lams))
    xe = len(lams) + 0.3
    for name, sig, rho, ls_ in settings:
        rr = r[(r.model == 'jepa') & (r.nuis == sig) & (r.rho == rho)]
        ll = l[(l.model == 'jepa') & (l.nuis == sig) & (l.rho == rho)]
        e = ll.groupby('lam').eff_r2.mean().reindex(lams)
        pl = rr.groupby('lam').plan_model_err_med.mean().reindex(lams)
        nu = rr.groupby('lam').nuis_r2_ho.mean().reindex(lams)
        top[0].plot(xs, e.values, color=C['sig'], ls=ls_, marker='o', ms=3, label='SIGReg, ' + name)
        top[1].plot(xs, pl.values, color=C['sig'], ls=ls_, marker='o', ms=3)
        if sig > 0:
            top[2].plot(xs, nu.values, color=C['sig'], ls=ls_, marker='o', ms=3)
        er = r[(r.model == 'jepa_ema') & (r.lam == 0) & (r.ema == 0.99) & (r.nuis == sig) & (r.rho == rho)]
        el = l[(l.model == 'jepa_ema') & (l.lam == 0) & (l.ema == 0.99) & (l.nuis == sig) & (l.rho == rho)].eff_r2.mean()
        mk = {'-': 'o', '--': 's', ':': 'v'}[ls_]
        top[0].scatter([xe], [el], color=C['ema'], marker=mk, s=16, zorder=3, label='EMA, ' + name)
        top[1].scatter([xe], [er.plan_model_err_med.mean()], color=C['ema'], marker=mk, s=16, zorder=3)
        if sig > 0:
            top[2].scatter([xe], [er.nuis_r2_ho.mean()], color=C['ema'], marker=mk, s=16, zorder=3)
    for ax, t in zip(top, ('a  effect accuracy, $h=8$', 'b  planning error', 'c  nuisance $R^2$ in latent')):
        ax.set_xticks(list(xs) + [xe])
        ax.set_xticklabels(['0', '.1', '.3', '1', '3', '10', '30', '100', 'EMA'], fontsize=6.3)
        ax.set_xlabel(r'SIGReg weight $\lambda$')
        ax.set_title(t, loc='left')
    top[1].set_ylim(0.1, 1.6)
    top[0].set_ylim(-0.1, 1.05)
    top[2].set_ylim(-0.05, 1.05)
    h, l_ = top[0].get_legend_handles_labels()
    order = [0, 2, 4, 1, 3, 5]
    fig.legend([h[i] for i in order], [l_[i] for i in order], ncol=6, loc='lower center', bbox_to_anchor=(0.5, 0.965),
               fontsize=6, handletextpad=0.3, columnspacing=0.9)
    # latent width (E7 for dz in {2,4,8,32}; dz=16 from E3/E2, identical configuration)
    w = pd.concat([R[R.exp == 'E7_dz'], R[(R.exp == 'E3_reg') & (R.fam == 'A')], R[(R.exp == 'E2_nuis') & (R.label == 'recon_H8')]])
    w = w[(w.nuis == 2.0) & w.rho.isin([0.0, 0.9])].drop_duplicates('id')
    series = (('jepa_l3_H4', 'sig', 'o', '-', r'SIGReg $\lambda$=3', True), ('jepa_l10_H4', 'sig', 's', '--', r'SIGReg $\lambda$=10', False),
              ('jepa_l30_H4', 'sig', 'D', ':', r'SIGReg $\lambda$=30', False), ('jepa_ema_l0_e0.99_H4', 'ema', '^', '-', 'EMA', False),
              ('recon_H8', 'rec8', 's', '-', r'Reconstruction ($H$=8)', False))
    dzs = [2, 4, 8, 16, 32]
    panels = ((0.0, 'plan_model_err_med', 'd  planning, white'), (0.9, 'plan_model_err_med', 'e  planning, slow'),
              (0.0, 'nuis_r2_ho', 'f  nuisance $R^2$, white'), (0.9, 'nuis_r2_ho', 'g  nuisance $R^2$, slow'))
    for ax, (rho, col, t) in zip(bot, panels):
        for lab, c, mk, ls_, nm, hollow in series:
            m = w[(w.label == lab) & (w.rho == rho)].groupby('dz')[col].mean().reindex(dzs)
            kw = dict(color=C[c], ls=ls_, marker=mk, ms=3.2, lw=1.2, label=nm)
            if hollow:
                kw.update(mfc='white', mec=C[c])
            ax.plot(dzs, m.values, **kw)
        ax.set_xscale('log', base=2)
        ax.set_xticks(dzs)
        ax.set_xticklabels([str(d) for d in dzs])
        ax.minorticks_off()
        ax.set_xlabel('latent width $d_z$ per node')
        ax.set_title(t, loc='left')
        if col == 'nuis_r2_ho':
            ax.set_ylim(-0.05, 1.05)
        else:
            ax.set_ylim(0.1, 2.0)
    h, l_ = bot[0].get_legend_handles_labels()
    fig.legend(h, l_, ncol=5, loc='lower center', bbox_to_anchor=(0.5, 0.455), fontsize=6, handletextpad=0.3, columnspacing=1.0)
    save(fig, out, 'fig_reg')


# ----------------------------------------------------------------------------
# what predicts planning
# ----------------------------------------------------------------------------
def diag_frame(R, L):
    exps = ['E0_main', 'E0_tuned', 'E0_long', 'E2_nuis', 'E2_nuisdim', 'E2_mix', 'E3_reg', 'E4_fam', 'E5_scale', 'E6_capacity',
            'E6_fixed', 'E7_dz', 'E8_remedy', 'E9_fam', 'E9_abl', 'E9_nuis', 'E9_main', 'E9_main_tuned', 'E10_dim',
            'E11_drive', 'E12_shared', 'E13_main_tuned', 'E13_nuis', 'E13_fam']
    r = R[R.exp.isin(exps) & ~R.model.isin(['oracle', 'random']) & (R.n == 20)].copy()
    l3 = L[L.exp.isin(exps) & (L['eval'] == 'er20') & (L.hz == 3)][['id', 'eff_r2', 'act_sens']].drop_duplicates('id')
    l8 = L[L.exp.isin(exps) & (L['eval'] == 'er20') & (L.hz == 8)][['id', 'eff_r2', 'state_r2']].drop_duplicates('id').rename(columns={'eff_r2': 'eff8', 'state_r2': 'state8'})
    r = r.drop_duplicates('id').merge(l3, on='id').merge(l8, on='id')
    r['kind'] = np.where(r.model.isin(['recon', 'hybrid']), 'recon', np.where(r.idw > 0, 'id', np.where(r.model == 'jepa_ema', 'ema', 'sig')))
    return r


def fig_diag(R, L, out):
    r = diag_frame(R, L)
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3))
    base = np.where(r.model.isin(['recon', 'hybrid']), 'rec8', np.where(r.model == 'jepa_ema', 'ema', 'sig'))
    r['base'] = base
    names = {'rec8': 'reconstruction / hybrid', 'sig': 'JEPA, SIGReg / VICReg / SG', 'ema': 'JEPA, EMA'}
    for c in ('rec8', 'sig', 'ema'):
        for withid in (False, True):
            t = r[(r.base == c) & ((r.idw > 0) == withid)]
            kw = dict(s=7, lw=0.7, facecolors='none', edgecolors=C[c], marker='D') if withid else dict(s=5, color=C[c], marker='o', lw=0, alpha=0.5)
            lab = names[c] + (' + inv. dyn.' if withid else '')
            axs[0].scatter(t.eff_r2.clip(-1, 1), t.plan_model_err_med, label=lab, **kw)
            t2 = t.dropna(subset=['plan_probe_err_med'])
            axs[1].scatter(t2.plan_probe_err_med, t2.plan_model_err_med, **kw)
            axs[2].scatter(t.act_sens.clip(1e-4, None), t.plan_model_err_med, **kw)
            t3 = t[t.nuis > 0].dropna(subset=['nuis_sens'])
            axs[3].scatter(t3.nuis_sens.clip(1e-3, None), t3.plan_model_err_med, **kw)
    axs[1].plot([0.1, 2], [0.1, 2], color=C['grey'], lw=0.8, ls=':')
    axs[0].set_xlabel('effect accuracy, $h=3$')
    axs[1].set_xlabel('planning error, probe cost')
    axs[2].set_xlabel('action sensitivity (label-free)')
    axs[2].set_xscale('log')
    axs[3].set_xlabel('nuisance share of distance')
    axs[3].set_xscale('log')
    for ax, t in zip(axs, ('a', 'b', 'c', 'd  nuisance runs')):
        ax.set_ylim(0.1, 2.0)
        ax.set_title(t, loc='left')
    axs[0].set_ylabel('planning error, latent cost')
    for ax in axs[1:]:
        ax.set_yticklabels([])
    h, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h, l_, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=6.5, markerscale=1.8)
    fig.tight_layout(w_pad=0.4)
    save(fig, out, 'fig_diag')
    st = {}
    for k in ('eff_r2', 'eff8', 'act_sens', 'nuis_r2_ho', 'lf_erank', 'lf_ro_nmse', 'lf_tf_nmse', 'nuis_sens', 'plan_probe_err_med'):
        t = r.dropna(subset=[k, 'plan_model_err_med'])
        st[k] = (spearmanr(t[k], t.plan_model_err_med)[0], len(t))
    tn = r[(r.nuis > 0)].dropna(subset=['act_sens', 'nuis_r2_ho'])
    st['act_sens_nuisonly'] = (spearmanr(tn.act_sens, tn.plan_model_err_med)[0], len(tn))
    st['nuis_r2_nuisonly'] = (spearmanr(tn.nuis_r2_ho, tn.plan_model_err_med)[0], len(tn))
    tn2 = r[(r.nuis > 0)].dropna(subset=['nuis_sens'])
    st['nuis_sens_nuisonly'] = (spearmanr(tn2.nuis_sens, tn2.plan_model_err_med)[0], len(tn2))
    nm = {'eff_r2': 'EffThree', 'eff8': 'EffEight', 'act_sens': 'ActSens', 'nuis_r2_ho': 'NuisRsq', 'lf_erank': 'Erank',
          'lf_ro_nmse': 'RoNmse', 'lf_tf_nmse': 'TfNmse', 'nuis_sens': 'NuisSens', 'plan_probe_err_med': 'ProbePlan',
          'act_sens_nuisonly': 'ActSensNuis', 'nuis_r2_nuisonly': 'NuisRsqNuis', 'nuis_sens_nuisonly': 'NuisSensNuis'}
    for k, (v, nn) in st.items():
        num('Rho' + nm[k], '\\ensuremath{%s}' % ('%.2f' % v).replace('-', '{-}'))
    num('DiagN', '{:,}'.format(len(r)))
    num('DiagNnuis', '{:,}'.format(len(tn2)))
    return r, st

# ----------------------------------------------------------------------------
# dynamics families
# ----------------------------------------------------------------------------
FAM_LABS = ['recon_H8', 'jepa_l10_H4', 'jepa_ema_l0_e0.99_H4', 'jepa_l10_H4_id1', 'jepa_ema_l0_e0.99_H4_id1', 'cswm_tn_H1']


def fam_frame(R):
    r = R[R.exp.isin(['E4_fam', 'E9_fam', 'E8_remedy', 'E13_fam']) & (R.topo == 'er')]
    r = r[r.label.isin(FAM_LABS + ['oracle'])]
    return r[(r.nuis == 0) | ((r.nuis == 2.0) & r.rho.isin([0.0, 0.9]))]


def fig_fam(R, out):
    r = fam_frame(R)
    fams = ['A', 'B', 'lin', 'sis', 'grn']
    fname = {'A': 'A', 'B': 'B', 'lin': 'Lin', 'sis': 'SIS', 'grn': 'GRN'}
    conds = [('clean', 0.0, 0.0), ('white nuisance ($\\rho_\\nu=0$)', 2.0, 0.0), ('slow nuisance ($\\rho_\\nu=0.9$)', 2.0, 0.9)]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
    w = 0.13
    for ax, (cn, sig, rho) in zip(axs, conds):
        for j, lab in enumerate(FAM_LABS):
            t = r[(r.label == lab) & (r.nuis == sig) & ((r.rho == rho) | (sig == 0))]
            m = t.groupby('fam').plan_model_err_med.mean().reindex(fams)
            sd = t.groupby('fam').plan_model_err_med.std().reindex(fams)
            x = np.arange(len(fams)) + (j - 2.5) * w
            kw = mkw(lab, 3.6)
            kw.pop('ls')
            ax.errorbar(x, m.values, yerr=sd.values, ls='none', lw=0.7, capsize=0, **kw)
        o = r[r.label == 'oracle'].groupby('fam').plan_model_err_med.mean().reindex(fams)
        for i, v in enumerate(o.values):
            ax.hlines(v, i - 0.42, i + 0.42, color=C['grey'], lw=1.0, ls=':', label='oracle simulator' if i == 0 else None)
        ax.set_xticks(range(len(fams)))
        ax.set_xticklabels([fname[f] for f in fams], fontsize=6.5)
        ax.set_title(cn, loc='left')
    axs[0].set_ylabel('planning error')
    axs[0].set_ylim(0.0, 1.55)
    h, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h, l_, ncol=6, loc='lower center', bbox_to_anchor=(0.5, 0.98), fontsize=6.3, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout()
    save(fig, out, 'fig_fam')


# ----------------------------------------------------------------------------
# real data table
# ----------------------------------------------------------------------------
def norman_table(res, out):
    rows = []
    for f in glob.glob(os.path.join(res, 'R_norman', '*.json')):
        rows += json.load(open(f))
    d = pd.DataFrame(rows)
    d['mode'] = d['mode'].fillna('-')
    d['graph'] = d['graph'].fillna('-')
    g = d.groupby(['mode', 'graph', 'method'])
    # mean over folds within a seed, then mean and std over the 3 seeds
    per_seed = d.groupby(['mode', 'graph', 'method', 'seed'])[['pear_top20_np', 'pear_all', 'mse_top20_np', 'int_pear_top20', 'addint_pear_top20_np']].mean()
    agg = per_seed.groupby(['mode', 'graph', 'method']).agg(['mean', 'std'])
    names = {'no_change': 'No change', 'mean_delta': 'Mean training change', 'additive': 'Additive (sum of singles)',
             'recon_l0': 'Reconstruction', 'jepa_l0': 'JEPA, no regulariser', 'jepa_l1': 'JEPA, SIGReg $\\lambda{=}1$',
             'jepa_l10': 'JEPA, SIGReg $\\lambda{=}10$', 'jepa_l10_id1': 'JEPA, SIGReg $\\lambda{=}10$ + ID'}
    lines = []
    def cell(m, sdv, d_=2):
        return ('%%.%df' % d_) % m + ('\\,{\\scriptsize$\\pm$%%.%df}' % d_) % sdv
    for meth in ('no_change', 'mean_delta', 'additive'):
        a = agg.loc[('-', '-', meth)]
        lines.append(' & '.join([names[meth], '--', '--', cell(a[('pear_top20_np', 'mean')], a[('pear_top20_np', 'std')]),
                                 cell(a[('pear_all', 'mean')], a[('pear_all', 'std')]), cell(a[('mse_top20_np', 'mean')], a[('mse_top20_np', 'std')], 3), '--', '--']) + ' \\\\')
    lines.append('\\midrule')
    for mode in ('mean', 'cell'):
        for graph in ('coexp', 'go'):
            for meth in ('recon_l0', 'jepa_l0', 'jepa_l1', 'jepa_l10', 'jepa_l10_id1'):
                if (mode, graph, meth) not in agg.index:
                    continue
                a = agg.loc[(mode, graph, meth)]
                lines.append(' & '.join([names[meth], mode, {'coexp': 'co-expr.', 'go': 'GO'}[graph],
                                         cell(a[('pear_top20_np', 'mean')], a[('pear_top20_np', 'std')]),
                                         cell(a[('pear_all', 'mean')], a[('pear_all', 'std')]),
                                         cell(a[('mse_top20_np', 'mean')], a[('mse_top20_np', 'std')], 3),
                                         cell(a[('int_pear_top20', 'mean')], a[('int_pear_top20', 'std')]),
                                         cell(a[('addint_pear_top20_np', 'mean')], a[('addint_pear_top20_np', 'std')])]) + ' \\\\')
            lines.append('\\midrule' if not (mode == 'cell' and graph == 'go') else '')
    open(os.path.join(out, 'tables', 'tab_norman.tex'), 'w').write('\n'.join(lines) + '\n')
    m = d.groupby('method').pear_top20_np.mean()
    num('NormAdd', m['additive'])
    num('NormMean', m['mean_delta'])
    best = d[~d.method.isin(['additive', 'mean_delta', 'no_change'])].groupby(['mode', 'graph', 'method']).pear_top20_np.mean()
    num('NormBestDeep', best.max())
    num('NormBestDeepName', '%s (%s, %s)' % (names[best.idxmax()[2]], best.idxmax()[0], best.idxmax()[1]))
    num('NormIntMax', d.groupby(['mode', 'graph', 'method']).int_pear_top20.mean().max())
    return agg


# ----------------------------------------------------------------------------
# appendix tables
# ----------------------------------------------------------------------------
def tuning_table(R, L, out):
    t = L[(L.exp == 'E1_tune') & (L['eval'] == 'er20')]
    eff = t.groupby(['model', 'H', 'lam', 'lr', 'h', 'dz']).eff_r2.mean().rename('eff')
    pl = R[R.exp == 'E1_tune'].groupby(['model', 'H', 'lam', 'lr', 'h', 'dz']).plan_model_err_med.mean().rename('plan')
    T = pd.concat([eff, pl], axis=1).reset_index()
    T['score'] = T.eff - T.plan
    lines = []
    for (mdl, H), g in T.groupby(['model', 'H']):
        g = g.sort_values('score', ascending=False).head(4)
        for _, r in g.iterrows():
            lines.append(' & '.join([{'jepa': 'JEPA, SIGReg', 'recon': 'Reconstruction'}[mdl], '%d' % H,
                                     ('%g' % r.lam) if mdl == 'jepa' else '--', '%g' % r.lr, '%d' % r.h, '%d' % r.dz,
                                     '%.3f' % r.eff, '%.3f' % r.plan, '%.3f' % r.score]) + ' \\\\')
        lines.append('\\midrule')
    open(os.path.join(out, 'tables', 'tab_tuning.tex'), 'w').write('\n'.join(lines[:-1]) + '\n')


def reg_table(R, L, out):
    r = R[(R.exp == 'E3_reg')]
    l = L[(L.exp == 'E3_reg') & (L['eval'] == 'er20')]
    labs = ['jepa_l0_H4', 'jepa_l0.1_H4', 'jepa_l0.3_H4', 'jepa_l1_H4', 'jepa_l3_H4', 'jepa_l10_H4', 'jepa_l30_H4', 'jepa_l100_H4',
            'jepa_sg_l1_H4', 'jepa_sg_l10_H4', 'jepa_vic_l1_H4', 'jepa_vic_l10_H4', 'jepa_ema_l0_e0.99_H4', 'jepa_ema_l0_e0.996_H4', 'jepa_ema_l10_e0.99_H4']
    nm = lambda x: (x.replace('jepa_sg_l', 'Stop-grad + SIGReg $\\lambda$=').replace('jepa_vic_l', 'VICReg $\\lambda$=')
                    .replace('jepa_ema_l0_e', 'EMA, decay ').replace('jepa_ema_l10_e0.99', 'EMA + SIGReg $\\lambda$=10').replace('jepa_l', 'SIGReg $\\lambda$=').replace('_H4', ''))
    lines = []
    for fam, sig, rho, cname in (('A', 0.0, 0.0, 'A, clean'), ('A', 2.0, 0.0, 'A, white'), ('A', 2.0, 0.9, 'A, slow'), ('B', 0.0, 0.0, 'B, clean')):
        lines.append('\\multicolumn{7}{l}{\\emph{%s}} \\\\' % cname)
        for lab in labs:
            rr = r[(r.label == lab) & (r.fam == fam) & (r.nuis == sig) & (r.rho == rho)]
            ll = l[(l.label == lab) & (l.fam == fam) & (l.nuis == sig) & (l.rho == rho)]
            if not len(rr):
                continue
            lines.append(' & '.join([nm(lab), '%d' % rr.seed.nunique(), '%.2f' % ll[ll.hz == 2].eff_r2.mean(), '%.2f' % ll[ll.hz == 8].eff_r2.mean(),
                                     '%.2f' % rr.plan_model_err_med.mean(), ('%.2f' % rr.nuis_r2_ho.mean()) if sig > 0 else '--', '%.1f' % rr.lf_erank.mean()]) + ' \\\\')
    open(os.path.join(out, 'tables', 'tab_reg.tex'), 'w').write('\n'.join(lines) + '\n')


def scale_table(R, L, out):
    r = R[R.exp == 'E5_scale']
    l = L[(L.exp == 'E5_scale') & (L['eval'] == 'er20') & (L.hz == 8)]
    lines = []
    for sc, scn in (('S', 'S: width 48, $d_z$ 16, 1k steps'), ('M', 'M: width 128, $d_z$ 32, 3k steps, 4$\\times$ data'), ('L', 'L: 50 nodes, width 256, $d_z$ 64, 6k steps, 8$\\times$ data')):
        lines.append('\\multicolumn{7}{l}{\\emph{%s}} \\\\' % scn)
        for sig, rho, cn in ((0.0, 0.0, 'clean'), (2.0, 0.0, 'white'), (2.0, 0.9, 'slow')):
            for lab in ('recon_H8', 'recon_H4', 'jepa_l10_H4'):
                rr = r[(r.scale == sc) & (r.label == lab) & (r.nuis == sig) & (r.rho == rho)]
                ll = l[(l.scale == sc) & (l.label == lab) & (l.nuis == sig) & (l.rho == rho)]
                if not len(rr):
                    continue
                lines.append(' & '.join([cn, NICE[lab], '%d' % rr.seed.nunique(), '%.2f' % ll.eff_r2.mean(), '%.2f' % rr.plan_model_err_med.mean(),
                                         '%.2f' % rr.plan_probe_err_med.mean(), ('%.2f' % rr.nuis_r2_ho.mean()) if sig > 0 else '--']) + ' \\\\')
    open(os.path.join(out, 'tables', 'tab_scale.tex'), 'w').write('\n'.join(lines) + '\n')


def _fmt(v, d=2):
    return '--' if pd.isna(v) else ('%%.%df' % d) % v


def generic_table(R, L, out, name, groups, cols=('eff8', 'plan', 'ctrl', 'probe', 'nu', 'act', 'share')):
    """groups: list of (heading or None, exps, label, nuis, rho, extra-filter dict, row-name)."""
    l3 = L[(L['eval'] == 'er20') & (L.hz == 3)][['id', 'act_sens']].drop_duplicates('id')
    l8 = L[(L['eval'] == 'er20') & (L.hz == 8)][['id', 'eff_r2']].drop_duplicates('id')
    lines = []
    for heading, exps, lab, sig, rho, extra, rname in groups:
        if heading is not None:
            lines.append('\\multicolumn{%d}{l}{\\emph{%s}} \\\\' % (len(cols) + 2, heading))
            if lab is None:
                continue
        r = R[R.exp.isin(exps) & (R.label == lab) & (R.nuis == sig) & ((R.rho == rho) | (sig == 0))]
        for k, v in extra.items():
            r = r[r[k] == v]
        r = r.drop_duplicates('id').merge(l3, on='id', how='left').merge(l8, on='id', how='left')
        if not len(r):
            continue
        vals = dict(eff8=r.eff_r2.mean(), plan=r.plan_model_err_med.mean(), ctrl=r.get('plan_ctrl_err_med', pd.Series(dtype=float)).mean(),
                    cons=r.get('plan_model_cons_err_med', pd.Series(dtype=float)).mean(),
                    probe=r.get('plan_probe_err_med', pd.Series(dtype=float)).mean(), nu=r.nuis_r2_ho.mean() if sig > 0 else np.nan,
                    act=r.act_sens.mean(), share=r.nuis_sens.mean() if sig > 0 else np.nan)
        lines.append(' & '.join([rname, '%d' % r.seed.nunique()] + [_fmt(vals[c]) for c in cols]) + ' \\\\')
    open(os.path.join(out, 'tables', name + '.tex'), 'w').write('\n'.join(lines) + '\n')


def extra_tables(R, L, out):
    M5 = [('recon_H8', NICE['recon_H8']), ('recon_H4', NICE['recon_H4']), ('hybrid_l10_H4', NICE['hybrid_l10_H4']),
          ('jepa_l10_H4', NICE['jepa_l10_H4']), ('jepa_ema_l0_e0.99_H4', NICE['jepa_ema_l0_e0.99_H4'])]
    MID = [('jepa_l10_H4_id1', NICE['jepa_l10_H4_id1']), ('jepa_ema_l0_e0.99_H4_id1', NICE['jepa_ema_l0_e0.99_H4_id1']),
           ('hybrid_l10_H4_id1', 'Hybrid + inv.\\ dyn.'), ('recon_H8_id1', 'Reconstruction ($H{=}8$) + inv.\\ dyn.'),
           ('cswm_tn_H1', NICE['cswm_tn_H1']), ('cswm_tn_H4', NICE['cswm_tn_H4'])]
    # nuisance extras: fixed, more channels, mixed
    g = []
    for sig in (1.0, 2.0, 4.0):
        g.append(('Fixed nuisance, $\\rho_\\nu=1$, $\\sigma_\\nu=%g$' % sig, [], None, 0, 0, {}, ''))
        for lab, nm in M5 + MID:
            g.append((None, ['E6_fixed', 'E8_remedy'], lab, sig, 1.0, {}, nm))
    for nd in (16, 64):
        for rho in (0.0, 0.9):
            g.append(('%d nuisance channels per node, $\\sigma_\\nu=2$, $\\rho_\\nu=%g$' % (nd, rho), [], None, 0, 0, {}, ''))
            for lab, nm in M5 + MID:
                g.append((None, ['E2_nuisdim', 'E10_dim'], lab, 2.0, rho, {'nuis_d': nd}, nm))
    for rho in (0.0, 0.9):
        g.append(('Mixed by a random rotation, $\\sigma_\\nu=2$, $\\rho_\\nu=%g$' % rho, [], None, 0, 0, {}, ''))
        for lab, nm in M5:
            g.append((None, ['E2_mix'], lab, 2.0, rho, {}, nm))
    generic_table(R, L, out, 'tab_nuis_extra', g)
    # inverse-dynamics ablations
    abl = [('jepa_l10_H4_id1', 'SIGReg $\\lambda$=10, ID weight 1'), ('jepa_l10_H4_id0.1', 'SIGReg $\\lambda$=10, ID weight 0.1'),
           ('jepa_l10_H4_id10', 'SIGReg $\\lambda$=10, ID weight 10'), ('jepa_l1_H4_id1', 'SIGReg $\\lambda$=1, ID weight 1'),
           ('jepa_l0_H4_id1', 'no regulariser, ID weight 1'), ('jepa_sg_l0_H4_id1', 'stop-gradient, ID weight 1'),
           ('jepa_ema_l0_e0.99_H4_id1', 'EMA, ID weight 1'), ('jepa_ema_l0_e0.99_H4_id0.1', 'EMA, ID weight 0.1'),
           ('jepa_ema_l0_e0.99_H4_id10', 'EMA, ID weight 10'), ('hybrid_l10_H4_id1', 'Hybrid, ID weight 1'),
           ('recon_H8_id1', 'Reconstruction ($H{=}8$), ID weight 1')]
    g = []
    for sig, rho, cn in ((0.0, 0.0, 'clean'), (2.0, 0.0, 'white nuisance, $\\sigma_\\nu=2$'), (2.0, 0.9, 'slow nuisance, $\\sigma_\\nu=2$, $\\rho_\\nu=0.9$')):
        g.append((cn.capitalize() if cn[0] != '$' else cn, [], None, 0, 0, {}, ''))
        for lab, nm in abl:
            g.append((None, ['E9_abl', 'E8_remedy'], lab, sig, rho, {}, nm))
    for sig in (1.0, 4.0):
        for rho in (0.0, 0.9, 0.99):
            g.append(('$\\sigma_\\nu=%g$, $\\rho_\\nu=%g$' % (sig, rho), [], None, 0, 0, {}, ''))
            for lab, nm in abl[:1] + abl[6:7]:
                g.append((None, ['E9_nuis'], lab, sig, rho, {}, nm))
    generic_table(R, L, out, 'tab_id_abl', g, cols=('eff8', 'plan', 'nu', 'act', 'share'))
    # capacity
    g = []
    for dz, h in ((16, 48), (32, 48), (64, 48), (32, 128), (64, 128)):
        for sig, rho, cn in ((0.0, 0.0, 'clean'), (2.0, 0.0, 'white'), (2.0, 0.9, 'slow')):
            g.append(('$d_z=%d$, width %d, %s' % (dz, h, cn), [], None, 0, 0, {}, ''))
            for lab, nm in [M5[0], M5[1], M5[3], M5[4]]:
                g.append((None, ['E6_capacity'] if dz != 16 else ['E2_nuis'], lab, sig, rho, {'dz': dz, 'h': h}, nm))
    generic_table(R, L, out, 'tab_capacity', g)


# ----------------------------------------------------------------------------
# revision: Proposition 3 check, action-driven distractor, real networks, baselines
# ----------------------------------------------------------------------------
def fig_theory_id(res_dir, out):
    from .linear_theory import pair_optimum
    f = os.path.join(res_dir, 'linear_theory_id.json')
    if not os.path.exists(f):
        return
    T = pd.DataFrame(json.load(open(f)))
    sg = [c for c in T.columns if c.startswith('sgd') and c.endswith('_state_r2')]
    T['sgd_state'] = T[sg].mean(1)
    T['sgd_lo'] = T[sg].min(1)
    T['sgd_hi'] = T[sg].max(1)
    off = 0.04
    mus = np.linspace(0, 2.0, 801)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True, gridspec_kw=dict(width_ratios=[1.7, 1.0]))
    ax = axs[0]
    cols = {0.9: C['ema'], 0.95: C['sig'], 0.99: C['rec8']}
    for rn, col in cols.items():
        t = T[(T.case == 'nuisance') & (T.rho_nu == rn)].sort_values('mu')
        ex = [pair_optimum(0.7, 0.5, rn, 0.0, m, n=4001) for m in mus]
        ax.plot(mus + off, ex, color=col, lw=1.3, label=r'$\rho_\nu=%g$' % rn)
        thr = (rn ** 2 - 0.74) / 0.49
        ax.plot([off, thr + off, thr + off, 2 + off], [0, 0, 1, 1], color=col, lw=0.8, ls=':')
        ax.errorbar(t.mu + off, t.sgd_state, yerr=[(t.sgd_state - t.sgd_lo).clip(0), (t.sgd_hi - t.sgd_state).clip(0)], color=col,
                    ls='none', marker='o', ms=3.8, mfc='white', mew=1.0, lw=0.8)
    ax.set_xscale('log')
    ax.set_xlim(0.03, 2.4)
    ax.set_xticks([off, 0.1 + off, 0.25 + off, 0.5 + off, 1 + off, 2 + off])
    ax.set_xticklabels(['0', '0.1', '0.25', '0.5', '1', '2'])
    ax.minorticks_off()
    ax.set_xlabel(r'inverse-dynamics weight $\mu$')
    ax.set_ylabel(r'state $R^2$ of the code')
    ax.set_title('a  state vs. slow nuisance', loc='left')
    h, l_ = ax.get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color='k', lw=1.3), Line2D([], [], color='k', lw=0.8, ls=':'),
          Line2D([], [], color='k', ls='none', marker='o', mfc='white', ms=3.8)]
    l_ += ['exact optimum', 'coordinate-aligned', 'SGD (3 seeds)']
    leg_h, leg_l = h, l_
    ax = axs[1]
    t = T[T.case == 'controllable'].sort_values('mu')
    ex = [pair_optimum(0.7, 0.5, 0.95, 0.3, m, n=4001) for m in mus]
    ax.plot(mus + off, ex, color=C['sig'], lw=1.3)
    ax.errorbar(t.mu + off, t.sgd_state, yerr=[(t.sgd_state - t.sgd_lo).clip(0), (t.sgd_hi - t.sgd_state).clip(0)], color=C['sig'],
                ls='none', marker='o', ms=3.8, mfc='white', mew=1.0, lw=0.8)
    ax.set_xscale('log')
    ax.set_xlim(0.03, 2.4)
    ax.set_xticks([off, 0.25 + off, 1 + off, 2 + off])
    ax.set_xticklabels(['0', '0.25', '1', '2'])
    ax.minorticks_off()
    ax.set_xlabel(r'inverse-dynamics weight $\mu$')
    ax.set_title('b  state vs. controllable distractor', loc='left')
    ax.legend(leg_h, leg_l, fontsize=6.2, loc='center', bbox_to_anchor=(0.5, 0.55), ncol=2, handlelength=1.8, columnspacing=1.0)
    ax.set_ylim(-0.05, 1.12)
    fig.tight_layout(w_pad=0.8)
    save(fig, out, 'fig_theory_id')


DRIVE_LABS = ['recon_H8', 'hybrid_l10_H4', 'jepa_l10_H4', 'jepa_ema_l0_e0.99_H4', 'jepa_l10_H4_id1', 'jepa_ema_l0_e0.99_H4_id1', 'cswm_tn_H1']


def fig_drive(R, out):
    r = R[R.exp == 'E11_drive']
    if not len(r):
        return
    conds = [(2.0, 0.9), (4.0, 0.9), (2.0, 0.5), (4.0, 0.5)]
    cname = [r'$\kappa$=2, $\rho_\nu$=0.9', r'$\kappa$=4, $\rho_\nu$=0.9', r'$\kappa$=2, $\rho_\nu$=0.5', r'$\kappa$=4, $\rho_\nu$=0.5']
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    w = 0.115
    for j, lab in enumerate(DRIVE_LABS):
        kw = mkw(lab, 3.6)
        kw.pop('ls')
        for ax, col in zip(axs, ('plan_model_err_med', 'plan_model_cons_err_med', 'nuis_sens')):
            t = r[r.label == lab]
            m = [t[(t.kappa == k) & (t.rho == rr)][col].mean() for k, rr in conds]
            sd = [t[(t.kappa == k) & (t.rho == rr)][col].std() for k, rr in conds]
            ax.errorbar(np.arange(4) + (j - 3) * w, m, yerr=sd, ls='none', lw=0.7, **kw)
    for ax, t in zip(axs, ('a  planning, unrelated goal distractor', 'b  planning, consistent goal distractor', 'c  nuisance share of distance')):
        ax.set_xticks(range(4))
        ax.set_xticklabels(cname, fontsize=5.8, rotation=20)
        ax.set_title(t, loc='left', fontsize=7.5)
    axs[0].set_ylabel('planning error')
    axs[1].set_ylabel('planning error')
    axs[0].set_ylim(0.1, 0.75)
    axs[1].set_ylim(0.1, 0.75)
    axs[2].set_ylim(0, 0.85)
    h, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h, l_, ncol=7, loc='lower center', bbox_to_anchor=(0.5, 0.98), fontsize=5.9, handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout(w_pad=0.5)
    save(fig, out, 'fig_drive')


REAL_ROWS = ['recon_H8', 'hybrid_l10_H4', 'jepa_l10_H4', 'jepa_ema_l0_e0.99_H4', 'jepa_l10_H4_id1', 'jepa_ema_l0_e0.99_H4_id1',
             'cswm_H1', 'cswm_tn_H1', 'dojepa_l10_H4', 'latsup_H4', 'oracle', 'random']


def real_table(R, L, out):
    r = R[R.exp == 'E14_real']
    if not len(r):
        return
    l = L[(L.exp == 'E14_real') & (L.hz == 8)]
    lines = []
    for sig, cn in ((0.0, 'no nuisance'), (2.0, 'slow nuisance, $\\sigma_\\nu=2$, $\\rho_\\nu=0.9$')):
        lines.append('\\multicolumn{7}{l}{\\emph{%s}} \\\\' % cn)
        for lab in REAL_ROWS:
            cells = [NICE[lab]]
            for fam, evs in (('kura', ('grid118s', 'grid118', 'grid89', 'grid300')), ):
                for ev in evs:
                    t = l[(l.label == lab) & (l.fam == fam) & (l.nuis == sig) & (l['eval'] == ev)]
                    cells.append('%.2f' % t.eff_r2.mean() if len(t) else '--')
            for fam in ('kura', 'meta'):
                if lab in ('oracle', 'random'):
                    t = r[(r.label == lab) & (r.fam == fam)]
                else:
                    t = r[(r.label == lab) & (r.fam == fam) & (r.nuis == sig)]
                cells.append(('%.2f\\,{\\scriptsize$\\pm$%.2f}' % (t.plan_model_err_med.mean(), t.plan_model_err_med.std())) if len(t) else '--')
            if lab in ('oracle', 'random') and sig > 0:
                continue
            lines.append(' & '.join(cells) + ' \\\\')
    open(os.path.join(out, 'tables', 'tab_real.tex'), 'w').write('\n'.join(lines) + '\n')
    g = r[(r.fam == 'kura') & (r.nuis == 2.0)].groupby('label').plan_model_err_med.mean()
    num('RealGridIdBest', g[['jepa_l10_H4_id1', 'jepa_ema_l0_e0.99_H4_id1']].min())


def base_table(R, L, out):
    r = R[R.exp.isin(['E13_fam', 'E4_fam', 'E9_fam', 'E8_remedy']) & (R.topo == 'er')]
    labs = ['recon_H8', 'jepa_l10_H4', 'jepa_ema_l0_e0.99_H4_id1', 'cswm_H1', 'cswm_tn_H1', 'cswm_tn_H4', 'dojepa_l10_H4', 'latsup_H4']
    fams = ['A', 'B', 'lin', 'sis', 'grn']
    lines = []
    for sig, rho, cn in ((0.0, 0.0, 'clean'), (2.0, 0.0, 'white nuisance'), (2.0, 0.9, 'slow nuisance')):
        lines.append('\\multicolumn{6}{l}{\\emph{%s}} \\\\' % cn)
        for lab in labs:
            t = r[(r.label == lab) & (r.nuis == sig) & ((r.rho == rho) | (sig == 0))]
            m = t.groupby('fam').plan_model_err_med.mean().reindex(fams)
            lines.append(' & '.join([NICE[lab]] + [_fmt(v) for v in m.values]) + ' \\\\')
    open(os.path.join(out, 'tables', 'tab_base_fam.tex'), 'w').write('\n'.join(lines) + '\n')


def corr_tables(R, L, out):
    g = []
    rows = [(l, NICE[l]) for l in DRIVE_LABS[:-1] + ['hybrid_l10_H4_id1', 'jepa_l1_H4_id1', 'cswm_tn_H1', 'cswm_tn_H4', 'latsup_H4']]
    for k in (2.0, 4.0):
        for rho in (0.5, 0.9):
            g.append(('Action-driven distractor, $\\kappa=%g$, $\\rho_\\nu=%g$' % (k, rho), [], None, 0, 0, {}, ''))
            for lab, nm in rows:
                g.append((None, ['E11_drive'], lab, 0.5, rho, {'kappa': k}, nm))
    generic_table(R, L, out, 'tab_drive', g, cols=('eff8', 'plan', 'cons', 'probe', 'nu', 'act', 'share'))
    g = []
    for rho in (0.0, 0.9):
        g.append(('Nuisance shared by all nodes, $\\sigma_\\nu=2$, $\\rho_\\nu=%g$' % rho, [], None, 0, 0, {}, ''))
        for lab, nm in [(l, NICE[l]) for l in DRIVE_LABS[:-1] + ['hybrid_l10_H4_id1', 'cswm_tn_H1', 'cswm_tn_H4']]:
            g.append((None, ['E12_shared'], lab, 2.0, rho, {'shared': 1.0}, nm))
    generic_table(R, L, out, 'tab_shared', g)


if __name__ == '__main__':
    res, out = sys.argv[1], sys.argv[2]
    fig_theory(res, out)
    R, L = load_tables(res)
    main_tables(R, L, out)
    main_tables(R, L, out, exps=('E0_main', 'E9_main'), tag='default')
    fig_main(R, L, out)
    fig_transfer(R, L, out)
    fig_nuis(R, out)
    print(nuis_table(R, L, out).round(3).to_string())
    fig_reg(R, L, out)
    dr, st = fig_diag(R, L, out)
    print(st)
    fig_fam(R, out)
    norman_table(res, out)
    tuning_table(R, L, out)
    reg_table(R, L, out)
    scale_table(R, L, out)
    extra_tables(R, L, out)
    main_tables(R, L, out, exps=('E0_long',), tag='long')
    fig_theory_id(res, out)
    fig_drive(R, out)
    real_table(R, L, out)
    base_table(R, L, out)
    corr_tables(R, L, out)
    with open(os.path.join(out, 'numbers.tex'), 'w') as f:
        for k, v in sorted(NUM.items()):
            f.write('\\newcommand{\\N%s}{%s}\n' % (k, v))
