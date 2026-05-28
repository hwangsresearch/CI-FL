"""Generate all final figures for paper."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs('results/figures_final', exist_ok=True)

# ============================================================
# Figure 1: Main Results Bar Chart
# ============================================================
methods = ['FedProx', 'FedAvg', 'PowerSGD\nr=1', 'LAG\nxi=0.1', 'FedPAQ\ns=8', 'Top-K\n30%', 'Top-K\n10%', 'CI-FL', 'Local\nOnly']
mort_auroc = [0.8211, 0.8149, 0.8184, 0.8171, 0.8145, 0.8107, 0.8082, 0.8054, 0.7988]
mort_std =   [0.0036, 0.0047, 0.0096, 0.0058, 0.0068, 0.0072, 0.0051, 0.0095, 0.0101]
sep_auroc = [0.8297, 0.8304, 0.8260, 0.8270, 0.8307, 0.8309, 0.8285, 0.8311, 0.8210]
sep_std =   [0.0056, 0.0050, 0.0007, 0.0014, 0.0039, 0.0015, 0.0004, 0.0033, 0.0058]

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
x = np.arange(len(methods))
colors_m = ['#888888']*2 + ['#4ECDC4']*5 + ['#FF6B6B'] + ['#888888']

axes[0].bar(x, mort_auroc, 0.5, yerr=mort_std, capsize=3, color=colors_m, edgecolor='black', linewidth=0.5)
axes[0].set_ylabel('AUROC', fontsize=12)
axes[0].set_title('(a) Mortality Prediction (MIMIC-IV, 3-seed)', fontsize=13)
axes[0].set_xticks(x)
axes[0].set_xticklabels(methods, fontsize=8)
axes[0].set_ylim(0.79, 0.83)
axes[0].axhline(y=0.8149, color='blue', linestyle='--', alpha=0.3, label='FedAvg baseline')
axes[0].legend(fontsize=9)

axes[1].bar(x, sep_auroc, 0.5, yerr=sep_std, capsize=3, color=colors_m, edgecolor='black', linewidth=0.5)
axes[1].set_ylabel('AUROC', fontsize=12)
axes[1].set_title('(b) Sepsis Detection (MIMIC-IV, 3-seed)', fontsize=13)
axes[1].set_xticks(x)
axes[1].set_xticklabels(methods, fontsize=8)
axes[1].set_ylim(0.81, 0.84)
axes[1].axhline(y=0.8304, color='blue', linestyle='--', alpha=0.3, label='FedAvg baseline')
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.savefig('results/figures_final/main_results_bar.png', dpi=150, bbox_inches='tight')
plt.close()
print('Fig 1: main_results_bar.png')

# ============================================================
# Figure 2: Communication-AUROC Trade-off Scatter
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

scatter_data = {
    'Mortality': {
        'CI-FL+FedPAQ': (0.37, 0.8112, 'red', '*', 200),
        'LAG 0.5': (0.62, 0.8146, 'green', 'D', 80),
        'FedPAQ s=8': (1.37, 0.8145, 'purple', 's', 80),
        'LAG 0.1': (1.39, 0.8171, 'green', 'D', 80),
        'Top-K 10%': (2.80, 0.8082, 'orange', '^', 80),
        'PowerSGD r=1': (3.63, 0.8184, 'cyan', 'p', 80),
        'CI-FL': (4.39, 0.8054, 'red', 'o', 120),
        'Top-K 30%': (8.41, 0.8107, 'orange', '^', 80),
        'LAG 0.01': (9.81, 0.8206, 'green', 'D', 80),
        'FedAvg': (14.06, 0.8149, 'blue', 'o', 100),
    },
    'Sepsis': {
        'CI-FL+FedPAQ': (0.38, 0.8289, 'red', '*', 200),
        'LAG 0.5': (0.55, 0.8234, 'green', 'D', 80),
        'FedPAQ s=8': (1.37, 0.8307, 'purple', 's', 80),
        'LAG 0.1': (1.42, 0.8270, 'green', 'D', 80),
        'Top-K 10%': (2.80, 0.8285, 'orange', '^', 80),
        'PowerSGD r=1': (3.63, 0.8260, 'cyan', 'p', 80),
        'CI-FL': (4.84, 0.8311, 'red', 'o', 120),
        'Top-K 30%': (8.41, 0.8309, 'orange', '^', 80),
        'LAG 0.01': (9.21, 0.8309, 'green', 'D', 80),
        'FedAvg': (14.06, 0.8304, 'blue', 'o', 100),
    }
}

for idx, (task, data) in enumerate(scatter_data.items()):
    for name, (comm, auroc, color, marker, size) in data.items():
        axes[idx].scatter(comm, auroc, c=color, marker=marker, s=size, label=name, edgecolors='black', linewidth=0.5, zorder=5)
    axes[idx].set_xlabel('Communication Cost (MB)', fontsize=12)
    axes[idx].set_ylabel('AUROC', fontsize=12)
    axes[idx].set_title(f'({chr(97+idx)}) {task}: Communication vs AUROC', fontsize=13)
    axes[idx].legend(fontsize=7, loc='lower right', ncol=2)
    axes[idx].grid(alpha=0.3)

axes[0].set_ylim(0.800, 0.825)
axes[1].set_ylim(0.820, 0.835)
plt.tight_layout()
plt.savefig('results/figures_final/comm_auroc_tradeoff.png', dpi=150, bbox_inches='tight')
plt.close()
print('Fig 2: comm_auroc_tradeoff.png')

# ============================================================
# Figure 3: tau Sensitivity (MIMIC + eICU)
# ============================================================
taus = [0.01, 0.05, 0.10, 0.15, 0.20]
mimic_mort = [0.8108, 0.8095, 0.8070, 0.8082, 0.7993]
mimic_sep = [0.8339, 0.8339, 0.8331, 0.8353, 0.8267]
eicu_mort = [0.7339, 0.7380, 0.7326, 0.7341, 0.7355]
eicu_sep = [0.7934, 0.7933, 0.7934, 0.7906, 0.7904]
mimic_comm = [13.53, 10.03, 7.00, 3.84, 0.63]
eicu_comm = [10.94, 9.72, 5.63, 2.59, 2.34]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(taus, mimic_mort, 'ro-', label='MIMIC Mortality', linewidth=2, markersize=8)
axes[0].plot(taus, mimic_sep, 'rs--', label='MIMIC Sepsis', linewidth=2, markersize=8)
axes[0].plot(taus, eicu_mort, 'bo-', label='eICU Mortality', linewidth=2, markersize=8)
axes[0].plot(taus, eicu_sep, 'bs--', label='eICU Sepsis', linewidth=2, markersize=8)
axes[0].axvline(x=0.15, color='gray', linestyle=':', alpha=0.5, label='tau=0.15')
axes[0].set_xlabel('tau', fontsize=12)
axes[0].set_ylabel('AUROC', fontsize=12)
axes[0].set_title('(a) tau vs AUROC', fontsize=13)
axes[0].legend(fontsize=9)
axes[0].grid(alpha=0.3)

axes[1].plot(taus, mimic_comm, 'ro-', label='MIMIC-IV', linewidth=2, markersize=8)
axes[1].plot(taus, eicu_comm, 'bo-', label='eICU-CRD', linewidth=2, markersize=8)
axes[1].axvline(x=0.15, color='gray', linestyle=':', alpha=0.5, label='tau=0.15')
axes[1].set_xlabel('tau', fontsize=12)
axes[1].set_ylabel('Communication (MB)', fontsize=12)
axes[1].set_title('(b) tau vs Communication Cost', fontsize=13)
axes[1].legend(fontsize=9)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('results/figures_final/tau_sensitivity_cross_dataset.png', dpi=150, bbox_inches='tight')
plt.close()
print('Fig 3: tau_sensitivity_cross_dataset.png')

# ============================================================
# Figure 4: Ablation Combined
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Distance metric
metrics_name = ['cosine', 'L2', 'L1']
aurocs_dm = [0.8205, 0.8149, 0.8149]
hits_dm = [0.629, 0.0, 0.0]
ax2 = axes[0].twinx()
axes[0].bar(metrics_name, aurocs_dm, color=['#FF6B6B','#CCCCCC','#CCCCCC'], edgecolor='black')
ax2.plot(metrics_name, hits_dm, 'ko-', linewidth=2, markersize=8, label='Hit Rate')
axes[0].set_ylabel('AUROC', fontsize=11)
ax2.set_ylabel('Cache Hit Rate', fontsize=11)
axes[0].set_title('(a) Distance Metric', fontsize=12)
axes[0].set_ylim(0.81, 0.825)
ax2.set_ylim(-0.05, 0.75)
ax2.legend(fontsize=9)

# LoRA rank
ranks = [2, 4, 8, 16]
mort_r = [0.8161, 0.8193, 0.8207, 0.8083]
sep_r = [0.8203, 0.8275, 0.8326, 0.8291]
x_r = np.arange(len(ranks))
axes[1].bar(x_r-0.15, mort_r, 0.3, label='Mortality', color='#FF6B6B', edgecolor='black')
axes[1].bar(x_r+0.15, sep_r, 0.3, label='Sepsis', color='#4ECDC4', edgecolor='black')
axes[1].set_xticks(x_r)
axes[1].set_xticklabels([f'r={r}' for r in ranks])
axes[1].set_ylabel('AUROC', fontsize=11)
axes[1].set_title('(b) LoRA Rank Sensitivity', fontsize=12)
axes[1].set_ylim(0.80, 0.84)
axes[1].legend(fontsize=9)

# Dropout
dropouts = [0, 10, 20, 30]
cifl_d = [0.8205, 0.8205, 0.8135, 0.7542]
fa_d = [0.8125, 0.8125, 0.8183, 0.8143]
axes[2].plot(dropouts, cifl_d, 'ro-', label='CI-FL', linewidth=2, markersize=8)
axes[2].plot(dropouts, fa_d, 'bs-', label='FedAvg', linewidth=2, markersize=8)
axes[2].set_xlabel('Client Dropout Rate (%)', fontsize=11)
axes[2].set_ylabel('AUROC', fontsize=11)
axes[2].set_title('(c) Client Dropout Robustness', fontsize=12)
axes[2].set_ylim(0.74, 0.83)
axes[2].legend(fontsize=9)
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('results/figures_final/ablation_combined.png', dpi=150, bbox_inches='tight')
plt.close()
print('Fig 4: ablation_combined.png')

# ============================================================
# Figure 5: Hybrid CI-FL + FedPAQ
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))
hybrid_methods = ['FedAvg', 'CI-FL', 'FedPAQ\ns=8', 'LAG\nxi=0.1', 'CI-FL+\nFedPAQ']
hybrid_comm = [14.06, 4.39, 1.37, 1.39, 0.37]
hybrid_auroc = [0.8149, 0.8054, 0.8145, 0.8171, 0.8112]
colors_h = ['#4169E1', '#FF6B6B', '#9370DB', '#2E8B57', '#8B0000']

bars = ax.bar(hybrid_methods, hybrid_comm, color=colors_h, alpha=0.7, edgecolor='black')
ax2 = ax.twinx()
ax2.plot(hybrid_methods, hybrid_auroc, 'ko-', linewidth=2, markersize=10, label='AUROC')
ax.set_ylabel('Communication Cost (MB)', fontsize=12)
ax2.set_ylabel('AUROC', fontsize=12)
ax.set_title('CI-FL + FedPAQ Hybrid: 97% Communication Savings', fontsize=13)
ax2.set_ylim(0.80, 0.82)
ax2.legend(fontsize=10)
for i, (comm, auroc) in enumerate(zip(hybrid_comm, hybrid_auroc)):
    ax.text(i, comm+0.3, f'{comm:.2f}MB', ha='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('results/figures_final/hybrid_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('Fig 5: hybrid_comparison.png')

# ============================================================
# Figure 6: eICU Cross-dataset Validation
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
eicu_methods = ['CI-FL', 'FedAvg', 'Local', 'Top-K\n30%', 'FedPAQ\ns=8']
eicu_mort_a = [0.7443, 0.7483, 0.7511, 0.7446, 0.7459]
eicu_mort_s = [0.0092, 0.0111, 0.0040, 0.0114, 0.0103]
eicu_sep_a = [0.7911, 0.7943, 0.7925, 0.7929, 0.7945]
eicu_sep_s = [0.0033, 0.0009, 0.0018, 0.0021, 0.0040]
x_e = np.arange(len(eicu_methods))
colors_e = ['#FF6B6B', '#4169E1', '#888888', '#FFA500', '#9370DB']

axes[0].bar(x_e, eicu_mort_a, 0.5, yerr=eicu_mort_s, capsize=4, color=colors_e, edgecolor='black')
axes[0].set_xticks(x_e)
axes[0].set_xticklabels(eicu_methods, fontsize=10)
axes[0].set_ylabel('AUROC', fontsize=12)
axes[0].set_title('(a) eICU Mortality', fontsize=13)
axes[0].set_ylim(0.72, 0.77)

axes[1].bar(x_e, eicu_sep_a, 0.5, yerr=eicu_sep_s, capsize=4, color=colors_e, edgecolor='black')
axes[1].set_xticks(x_e)
axes[1].set_xticklabels(eicu_methods, fontsize=10)
axes[1].set_ylabel('AUROC', fontsize=12)
axes[1].set_title('(b) eICU Sepsis', fontsize=13)
axes[1].set_ylim(0.78, 0.80)

plt.tight_layout()
plt.savefig('results/figures_final/eicu_validation.png', dpi=150, bbox_inches='tight')
plt.close()
print('Fig 6: eicu_validation.png')

print('\nAll 6 figures saved to results/figures_final/')
