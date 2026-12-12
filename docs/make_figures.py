"""Regenerate docs/*.png from results/summary.csv."""
import csv, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows = list(csv.DictReader(open('results/summary.csv')))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
BLUE, GRAY, INK, INK2, GRID, AXIS = '#257de0', '#8a8a8a', '#191919', '#666666', '#e7e7e7', '#c2c2c2'

def style(ax):
    for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(AXIS); ax.tick_params(colors=INK2, length=0)

# Figure 1: all ten configurations
names = [r['run'] for r in rows][::-1]
fig, axs = plt.subplots(1, 3, figsize=(11, 4.3), sharey=True)
for ax, (k, title, xl) in zip(axs, [('ifeval', 'IFEval', (72, 82)), ('math500', 'MATH-500', (54, 62)), ('mbpp', 'MBPP', (74, 79))]):
    for yi, (n, v) in enumerate(zip(names, [float(r[k]) for r in rows][::-1])):
        hi = n == 'R1'
        ax.plot([xl[0], v], [yi, yi], color=GRID, lw=1, zorder=1)
        ax.scatter(v, yi, s=70 if hi else 46, color=BLUE if hi else GRAY, edgecolor='white', linewidth=2, zorder=3)
        ax.text(v + (xl[1] - xl[0]) * 0.02, yi, f'{v:.1f}', va='center', fontsize=8.5, color=INK if hi else INK2)
    ax.set_xlim(*xl); ax.set_title(title, fontsize=10.5, color=INK, loc='left')
    style(ax); ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
axs[0].set_yticks(range(len(names))); axs[0].set_yticklabels(names)
for t in axs[0].get_yticklabels():
    if t.get_text() == 'R1': t.set_color(BLUE); t.set_fontweight('bold')
fig.suptitle('Ten SFT configurations: R1 (blue) has the best average', x=0.01, ha='left', fontsize=12, color=INK)
fig.text(0.01, 0.01, 'Accuracy (%), greedy decoding, full benchmarks. Base model: 47.5 / 17.0 / 63.8. '
         'R1–R4: mixture factorial; T0–T4: one change from R1; R1-repro: exact rerun of R1.', fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 0.95)); fig.savefig('docs/sft_sweep.png', dpi=160, facecolor='white'); plt.close()

# Figure 2: main effects vs the seed difference
s = {r['run']: {k: float(r[k]) for k in ('ifeval', 'math500', 'mbpp')} for r in rows}
def eff(t):
    return dict(I=(s['R2'][t] + s['R4'][t] - s['R1'][t] - s['R3'][t]) / 2,
                M=(s['R3'][t] + s['R4'][t] - s['R1'][t] - s['R2'][t]) / 2,
                C=(s['R1'][t] + s['R4'][t] - s['R2'][t] - s['R3'][t]) / 2,
                S=s['T0'][t] - s['R1'][t])
labs = [('I', 'More instruction\n(10.2K vs 3K)'), ('M', 'Repeat GSM8K\n(x2 vs x1)'), ('C', 'More code\n(18K vs 10K)')][::-1]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, (k, title) in zip(axs, [('ifeval', 'IFEval'), ('math500', 'MATH-500'), ('mbpp', 'MBPP')]):
    e = eff(k); band = abs(e['S'])
    ax.axvspan(-band, band, color='#f1f1f1', zorder=0); ax.axvline(0, color=AXIS, lw=1)
    for yi, (key, _) in enumerate(labs):
        v = round(e[key], 1) + 0.0
        ax.plot([0, v], [yi, yi], color=BLUE, lw=2, solid_capstyle='round', zorder=2)
        ax.scatter(v, yi, s=50, color=BLUE, edgecolor='white', linewidth=2, zorder=3)
        txt = '0.0' if v == 0 else f'{v:+.1f}'
        ax.text(v + (0.15 if v >= 0 else -0.15), yi + 0.22, txt, ha='left' if v >= 0 else 'right', fontsize=8.5, color=INK)
    ax.set_xlim(-3.5, 3.5); ax.set_ylim(-0.6, 2.7)
    ax.set_title(f'{title}   (seed band ±{band:.1f})', fontsize=10, color=INK, loc='left'); style(ax)
axs[0].set_yticks(range(3)); axs[0].set_yticklabels([l for _, l in labs])
fig.suptitle('Mixture main effects are comparable to the seed difference', x=0.01, ha='left', fontsize=12, color=INK)
fig.text(0.01, 0.01, 'Percentage points, high level minus low level (2^(3−1) design; each main effect aliased with a two-factor '
         'interaction). Gray band: |T0 − R1|, the change from a new seed alone.', fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.05, 1, 0.93)); fig.savefig('docs/main_effects.png', dpi=160, facecolor='white')
