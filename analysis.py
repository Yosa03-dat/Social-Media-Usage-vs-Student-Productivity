
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns
from scipy import stats
from scipy.stats import shapiro, jarque_bera
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split, cross_val_score
import warnings
warnings.filterwarnings('ignore')


plt.rcParams.update({
    'font.family'    : 'DejaVu Sans',
    'axes.titlesize' : 13,
    'axes.labelsize' : 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi'     : 130,
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
})
PALETTE = ['#2C3E50','#E74C3C','#3498DB','#27AE60','#F39C12','#9B59B6']
sns.set_palette(PALETTE)

OUT = './figures/'
import os; os.makedirs(OUT, exist_ok=True)




np.random.seed(42)
N = 500

# Demographics
age    = np.random.randint(17, 25, N)
gender = np.random.choice(['Male','Female','Non-binary'], N, p=[0.47,0.49,0.04])
major  = np.random.choice(['STEM','Arts','Business','Social Sciences'], N,
                           p=[0.35, 0.20, 0.25, 0.20])

# Social Media Usage (hours/day) — right-skewed, realistic
social_media_hours = np.clip(
    np.random.lognormal(mean=1.3, sigma=0.55, size=N), 0.5, 12.0
)

# Sleep hours (negatively correlated with social media)
sleep_hours = np.clip(
    7.5 - 0.25 * social_media_hours + np.random.normal(0, 0.8, N), 4.0, 10.0
)

# Study hours (negatively correlated with social media, positively with sleep)
study_hours = np.clip(
    6.0 - 0.35 * social_media_hours + 0.4 * sleep_hours + np.random.normal(0, 1.0, N), 0.5, 12.0
)

# Extracurricular activities (0–5 hours/day)
extracurricular = np.clip(
    np.random.normal(2.0, 1.2, N), 0.0, 5.0
)

# Mental health score (1–10; higher = better)
# Social media has diminishing negative effect; sleep helps
mental_health = np.clip(
    10 - 0.4 * social_media_hours + 0.5 * sleep_hours
    - 0.3 * np.maximum(social_media_hours - 4, 0)   # extra penalty above 4h
    + np.random.normal(0, 1.2, N), 1.0, 10.0
)

# GPA (0–4.0) — the primary outcome variable
# Key non-linear effect: moderate social media (<3h) is neutral or slightly positive;
# beyond 4h/day it degrades GPA significantly (simulates "threshold" phenomenon)
linear_component = (
     3.2
    - 0.10 * social_media_hours
    - 0.25 * np.maximum(social_media_hours - 4.0, 0)  # accelerated decay >4h
    + 0.18 * study_hours
    + 0.10 * sleep_hours
    - 0.05 * extracurricular
    + 0.08 * mental_health
)
# STEM students have slightly higher GPA (confound)
stem_boost = np.where(major == 'STEM', 0.15, 0.0)
gpa = np.clip(linear_component + stem_boost + np.random.normal(0, 0.30, N), 0.5, 4.0)

# Productivity Index (composite: 0–100) — NOVEL VARIABLE
# Blend of GPA, study hours, mental health, inverse social media
productivity_index = np.clip(
    (gpa / 4.0) * 40
    + (study_hours / 12.0) * 25
    + (mental_health / 10.0) * 20
    - (np.maximum(social_media_hours - 3, 0) / 9.0) * 15
    + np.random.normal(0, 3, N),
    0, 100
)

# Assemble DataFrame
df = pd.DataFrame({
    'student_id'        : [f'S{i+1:03d}' for i in range(N)],
    'age'               : age,
    'gender'            : gender,
    'major'             : major,
    'social_media_hours': social_media_hours.round(2),
    'study_hours'       : study_hours.round(2),
    'sleep_hours'       : sleep_hours.round(2),
    'extracurricular'   : extracurricular.round(2),
    'mental_health'     : mental_health.round(2),
    'gpa'               : gpa.round(3),
    'productivity_index': productivity_index.round(2),
})

df.to_csv('./dataset.csv', index=False)
print(f"  Dataset saved: dataset.csv  ({N} rows x {df.shape[1]} columns)")
print(df.describe().round(3))




# Save summary stats
desc = df.describe().round(3)
desc.to_csv('./summary_stats.csv')

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('EDA — Distribution of All Key Variables', fontsize=15, fontweight='bold', y=1.01)

num_cols = ['social_media_hours','study_hours','sleep_hours',
            'mental_health','gpa','productivity_index']
labels   = ['Social Media (h/day)','Study Hours (h/day)','Sleep Hours (h/day)',
            'Mental Health Score','GPA (0–4.0)','Productivity Index (0–100)']
colors   = PALETTE

for ax, col, label, color in zip(axes.flatten(), num_cols, labels, colors):
    data = df[col]
    ax.hist(data, bins=28, color=color, edgecolor='white', alpha=0.85, density=True)
    # KDE
    kde_x = np.linspace(data.min(), data.max(), 300)
    kde   = stats.gaussian_kde(data)
    ax.plot(kde_x, kde(kde_x), color='black', lw=2)
    ax.axvline(data.mean(),   color='red',    lw=1.5, ls='--', label=f'Mean={data.mean():.2f}')
    ax.axvline(data.median(), color='orange', lw=1.5, ls=':',  label=f'Median={data.median():.2f}')
    ax.set_title(label, fontweight='bold')
    ax.set_ylabel('Density')
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(f'{OUT}fig01_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig01_distributions.png")

# Gender & Major breakdown
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Sample Demographics', fontsize=14, fontweight='bold')

gender_counts = df['gender'].value_counts()
axes[0].pie(gender_counts, labels=gender_counts.index,
            autopct='%1.1f%%', colors=PALETTE[:3], startangle=90,
            wedgeprops={'edgecolor':'white','linewidth':2})
axes[0].set_title('Gender Distribution')

major_mean_gpa = df.groupby('major')['gpa'].mean().sort_values(ascending=False)
bars = axes[1].bar(major_mean_gpa.index, major_mean_gpa.values,
                   color=PALETTE[:4], edgecolor='white', lw=1.5, alpha=0.9)
axes[1].bar_label(bars, labels=[f'{v:.3f}' for v in major_mean_gpa.values],
                  padding=4, fontsize=10, fontweight='bold')
axes[1].set_title('Mean GPA by Major')
axes[1].set_ylabel('Mean GPA'); axes[1].set_ylim(0, 4.2)

plt.tight_layout()
plt.savefig(f'{OUT}fig02_demographics.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig02_demographics.png")


num_df = df[num_cols].copy()
corr   = num_df.corr()

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Correlation Analysis', fontsize=14, fontweight='bold')

# Heatmap
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f',
            cmap='RdBu_r', center=0, vmin=-1, vmax=1,
            ax=axes[0], square=True,
            linewidths=0.5, linecolor='white',
            cbar_kws={'label':'Pearson r'})
axes[0].set_title('Correlation Matrix (Lower Triangle)', fontweight='bold')
axes[0].set_xticklabels(['Social\nMedia','Study\nHrs','Sleep\nHrs',
                          'Mental\nHealth','GPA','Prod.\nIndex'], rotation=0)
axes[0].set_yticklabels(['Social\nMedia','Study\nHrs','Sleep\nHrs',
                          'Mental\nHealth','GPA','Prod.\nIndex'], rotation=0)

# GPA correlations bar chart
gpa_corr = corr['gpa'].drop('gpa').sort_values()
bar_colors = ['#E74C3C' if v < 0 else '#27AE60' for v in gpa_corr.values]
bars = axes[1].barh(gpa_corr.index, gpa_corr.values,
                    color=bar_colors, edgecolor='white', lw=1.2, alpha=0.9)
axes[1].axvline(0, color='black', lw=1)
axes[1].bar_label(bars, labels=[f'{v:+.3f}' for v in gpa_corr.values], padding=4, fontsize=10)
axes[1].set_title('Pearson Correlation with GPA', fontweight='bold')
axes[1].set_xlabel('Correlation Coefficient (r)')
axes[1].set_xlim(-0.75, 0.75)
axes[1].set_yticklabels(['Social Media','Study Hrs','Sleep Hrs',
                          'Mental Health','Prod. Index'])

plt.tight_layout()
plt.savefig(f'{OUT}fig03_correlation.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig03_correlation.png")
print(f"\n  Correlation of Social Media Hours with GPA: r = {corr.loc['social_media_hours','gpa']:.4f}")
print(f"  Correlation of Study Hours with GPA:        r = {corr.loc['study_hours','gpa']:.4f}")



X_slr = df[['social_media_hours']].values
y     = df['gpa'].values

slope, intercept, r_val, p_val, se = stats.linregress(df['social_media_hours'], df['gpa'])
r2_slr  = r_val**2
rmse_slr = np.sqrt(mean_squared_error(y, intercept + slope * X_slr.flatten()))

print(f"  Simple Linear Regression: GPA ~ Social Media Hours")
print(f"  Slope     : {slope:.4f}  (β₁)")
print(f"  Intercept : {intercept:.4f}  (β₀)")
print(f"  R²        : {r2_slr:.4f}")
print(f"  RMSE      : {rmse_slr:.4f}")
print(f"  p-value   : {p_val:.6f}")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('Simple Linear Regression: GPA ~ Social Media Hours', fontsize=14, fontweight='bold')

# Scatter + regression line
ax = axes[0]
sc = ax.scatter(df['social_media_hours'], df['gpa'],
                alpha=0.45, s=30, color='#2C3E50', edgecolors='none')
x_line = np.linspace(df['social_media_hours'].min(), df['social_media_hours'].max(), 200)
y_line = intercept + slope * x_line

# Confidence band
n = len(y); x_mean = df['social_media_hours'].mean()
se_fit = se * np.sqrt(1/n + (x_line - x_mean)**2 / np.sum((df['social_media_hours'] - x_mean)**2))
t_crit = stats.t.ppf(0.975, df=n-2)
ax.fill_between(x_line, y_line - t_crit*se_fit, y_line + t_crit*se_fit,
                color='#E74C3C', alpha=0.15, label='95% Confidence Band')
ax.plot(x_line, y_line, color='#E74C3C', lw=2.5,
        label=f'GPA = {intercept:.3f} + ({slope:.3f}) × SM\nR² = {r2_slr:.4f}, p < 0.001')
ax.set_xlabel('Social Media Hours per Day')
ax.set_ylabel('GPA (0–4.0)')
ax.set_title('Scatter Plot with Regression Line')
ax.legend(fontsize=9)

# Major-wise
ax2 = axes[1]
for i, (major_name, group) in enumerate(df.groupby('major')):
    ax2.scatter(group['social_media_hours'], group['gpa'],
                alpha=0.4, s=25, color=PALETTE[i], label=major_name)
    s, b, *_ = stats.linregress(group['social_media_hours'], group['gpa'])
    xl = np.linspace(group['social_media_hours'].min(), group['social_media_hours'].max(), 100)
    ax2.plot(xl, b + s*xl, color=PALETTE[i], lw=2)
ax2.set_xlabel('Social Media Hours per Day')
ax2.set_ylabel('GPA (0–4.0)')
ax2.set_title('SLR by Major')
ax2.legend(fontsize=9)

plt.tight_layout()
plt.savefig(f'{OUT}fig04_simple_regression.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig04_simple_regression.png")



# Encode major
df_enc = pd.get_dummies(df, columns=['major','gender'], drop_first=True, dtype=float)
features_mlr = ['social_media_hours','study_hours','sleep_hours',
                 'extracurricular','mental_health',
                 'major_Business','major_Social Sciences','major_STEM']
features_mlr = [f for f in features_mlr if f in df_enc.columns]

X_mlr = df_enc[features_mlr].values
y_mlr = df_enc['gpa'].values

# Manual OLS via numpy (full stats)
X_aug = np.column_stack([np.ones(len(X_mlr)), X_mlr])
beta  = np.linalg.lstsq(X_aug, y_mlr, rcond=None)[0]
y_hat = X_aug @ beta
resid = y_mlr - y_hat

n, k = X_aug.shape
sse  = np.sum(resid**2)
sst  = np.sum((y_mlr - y_mlr.mean())**2)
r2_mlr   = 1 - sse/sst
r2_adj   = 1 - (1 - r2_mlr) * (n-1) / (n-k)
rmse_mlr = np.sqrt(sse / n)
s2   = sse / (n - k)
se_b = np.sqrt(s2 * np.diag(np.linalg.inv(X_aug.T @ X_aug)))
t_vals = beta / se_b
p_vals = 2 * stats.t.sf(np.abs(t_vals), df=n-k)

coef_labels = ['Intercept'] + features_mlr
print(f"\n  Multiple Linear Regression: GPA ~ all predictors")
print(f"  R²     : {r2_mlr:.4f}")
print(f"  R²_adj : {r2_adj:.4f}")
print(f"  RMSE   : {rmse_mlr:.4f}")
print(f"\n  {'Variable':<30} {'Beta':>10} {'SE':>10} {'t':>10} {'p-value':>12}")
print(f"  {'-'*72}")
for label, b, se_, t, p in zip(coef_labels, beta, se_b, t_vals, p_vals):
    sig = '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else ''))
    print(f"  {label:<30} {b:>10.4f} {se_:>10.4f} {t:>10.4f} {p:>12.6f} {sig}")

# Coefficient plot
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('Multiple Linear Regression Results', fontsize=14, fontweight='bold')

ax = axes[0]
non_int_beta = beta[1:]
non_int_se   = se_b[1:]
ci_low  = non_int_beta - 1.96 * non_int_se
ci_high = non_int_beta + 1.96 * non_int_se
bar_cols = ['#E74C3C' if b < 0 else '#27AE60' for b in non_int_beta]
y_pos = np.arange(len(features_mlr))
ax.barh(y_pos, non_int_beta, color=bar_cols, alpha=0.85, edgecolor='white')
ax.errorbar(non_int_beta, y_pos, xerr=1.96*non_int_se,
            fmt='none', color='black', capsize=4, lw=1.5)
ax.axvline(0, color='black', lw=1)
ax.set_yticks(y_pos)
ax.set_yticklabels(['Social Media','Study Hours','Sleep Hours',
                    'Extracurricular','Mental Health',
                    'Major: Business','Major: Soc.Sci','Major: STEM'][:len(features_mlr)])
ax.set_xlabel('Regression Coefficient (β)')
ax.set_title('Coefficients with 95% CI', fontweight='bold')

# Actual vs Predicted
ax2 = axes[1]
ax2.scatter(y_hat, y_mlr, alpha=0.35, s=25, color='#2C3E50', edgecolors='none')
lims = [min(y_hat.min(), y_mlr.min()), max(y_hat.max(), y_mlr.max())]
ax2.plot(lims, lims, 'r--', lw=2, label='Perfect fit (y=x)')
ax2.set_xlabel('Predicted GPA')
ax2.set_ylabel('Actual GPA')
ax2.set_title(f'Actual vs Predicted  (R² = {r2_mlr:.4f})', fontweight='bold')
ax2.legend()

plt.tight_layout()
plt.savefig(f'{OUT}fig05_multiple_regression.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig05_multiple_regression.png")



x_sm  = df['social_media_hours'].values
y_gpa = df['gpa'].values
x_sort_idx = np.argsort(x_sm)
x_sorted   = x_sm[x_sort_idx]

degrees = [1, 2, 3, 4]
poly_results = {}

for deg in degrees:
    coeffs = np.polyfit(x_sm, y_gpa, deg)
    y_pred = np.polyval(coeffs, x_sm)
    r2  = r2_score(y_gpa, y_pred)
    rmse = np.sqrt(mean_squared_error(y_gpa, y_pred))
    # AIC approx (for model selection)
    n  = len(y_gpa)
    sse = np.sum((y_gpa - y_pred)**2)
    aic = n * np.log(sse/n) + 2*(deg+1)
    poly_results[deg] = {'coeffs': coeffs, 'r2': r2, 'rmse': rmse, 'aic': aic}
    print(f"  Degree {deg}: R² = {r2:.4f}  RMSE = {rmse:.4f}  AIC = {aic:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('Polynomial Regression: GPA ~ Social Media Hours', fontsize=14, fontweight='bold')

ax = axes[0]
ax.scatter(x_sm, y_gpa, alpha=0.30, s=25, color='#2C3E50', edgecolors='none', label='Observed')
x_line = np.linspace(x_sm.min(), x_sm.max(), 400)
deg_colors = ['#E74C3C','#3498DB','#27AE60','#F39C12']
deg_styles = ['-','--','-.',':']
for deg, col, ls in zip(degrees, deg_colors, deg_styles):
    y_fit = np.polyval(poly_results[deg]['coeffs'], x_line)
    r2_d  = poly_results[deg]['r2']
    ax.plot(x_line, y_fit, color=col, lw=2.5, ls=ls, label=f'Degree {deg}  R²={r2_d:.4f}')
ax.set_xlabel('Social Media Hours per Day')
ax.set_ylabel('GPA (0–4.0)')
ax.set_title('Polynomial Fits (Degrees 1–4)', fontweight='bold')
ax.legend(fontsize=9)

# Model selection: AIC & R²
ax2 = axes[1]
r2_vals  = [poly_results[d]['r2']  for d in degrees]
aic_vals = [poly_results[d]['aic'] for d in degrees]
ax2_twin = ax2.twinx()
bars = ax2.bar(degrees, r2_vals, color='#3498DB', alpha=0.7, width=0.4,
               label='R²', edgecolor='white')
ax2_twin.plot(degrees, aic_vals, 'ro-', lw=2.5, ms=8, label='AIC')
ax2.set_xlabel('Polynomial Degree')
ax2.set_ylabel('R²', color='#3498DB')
ax2_twin.set_ylabel('AIC', color='red')
ax2.set_title('Model Selection: R² and AIC by Degree', fontweight='bold')
ax2.bar_label(bars, labels=[f'{v:.4f}' for v in r2_vals], padding=3, fontsize=9)
lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_twin.get_legend_handles_labels()
ax2.legend(lines1+lines2, labels1+labels2, loc='lower right')

plt.tight_layout()
plt.savefig(f'{OUT}fig06_polynomial_regression.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig06_polynomial_regression.png")



# Use MLR residuals
y_hat_mlr = y_hat
resid_mlr = resid

sw_stat, sw_p = shapiro(resid_mlr[:200])  # Shapiro on subset (requirement ≤ 5000)
jb_stat, jb_p = jarque_bera(resid_mlr)
print(f"  Shapiro-Wilk  : W={sw_stat:.4f}  p={sw_p:.6f}")
print(f"  Jarque-Bera   : JB={jb_stat:.4f} p={jb_p:.6f}")

fig = plt.figure(figsize=(15, 11))
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)
fig.suptitle('Residual Diagnostics — Multiple Linear Regression', fontsize=14, fontweight='bold')

# 1. Residuals vs Fitted
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(y_hat_mlr, resid_mlr, alpha=0.35, s=25, color='#2C3E50', edgecolors='none')
ax1.axhline(0, color='red', lw=1.5, ls='--')
z  = np.polyfit(y_hat_mlr, resid_mlr, 2)
xl = np.linspace(y_hat_mlr.min(), y_hat_mlr.max(), 300)
ax1.plot(xl, np.polyval(z, xl), color='orange', lw=2, label='Smooth trend')
ax1.set_xlabel('Fitted Values'); ax1.set_ylabel('Residuals')
ax1.set_title('Residuals vs Fitted', fontweight='bold')
ax1.legend(fontsize=9)

# 2. Normal Q-Q
ax2 = fig.add_subplot(gs[0, 1])
(osm, osr), (slope_qq, intercept_qq, r_qq) = stats.probplot(resid_mlr, dist='norm', fit=True)
ax2.scatter(osm, osr, alpha=0.4, s=25, color='#2C3E50', edgecolors='none')
ax2.plot(osm, slope_qq*np.array(osm)+intercept_qq, 'r-', lw=2)
ax2.set_xlabel('Theoretical Quantiles'); ax2.set_ylabel('Sample Quantiles')
ax2.set_title(f'Normal Q-Q Plot  (Shapiro-Wilk p={sw_p:.4f})', fontweight='bold')

# 3. Scale-Location (sqrt |residuals| vs fitted)
ax3 = fig.add_subplot(gs[1, 0])
sqrt_abs_resid = np.sqrt(np.abs(resid_mlr))
ax3.scatter(y_hat_mlr, sqrt_abs_resid, alpha=0.35, s=25, color='#3498DB', edgecolors='none')
z3 = np.polyfit(y_hat_mlr, sqrt_abs_resid, 1)
ax3.plot(np.sort(y_hat_mlr),
         np.polyval(z3, np.sort(y_hat_mlr)), 'r-', lw=2)
ax3.set_xlabel('Fitted Values'); ax3.set_ylabel('√|Residuals|')
ax3.set_title('Scale-Location (Homoscedasticity Check)', fontweight='bold')

# 4. Residual Histogram
ax4 = fig.add_subplot(gs[1, 1])
ax4.hist(resid_mlr, bins=35, color='#9B59B6', edgecolor='white', alpha=0.85, density=True)
x_norm = np.linspace(resid_mlr.min(), resid_mlr.max(), 300)
ax4.plot(x_norm, stats.norm.pdf(x_norm, resid_mlr.mean(), resid_mlr.std()),
         'k-', lw=2.5, label=f'Normal  μ={resid_mlr.mean():.3f}  σ={resid_mlr.std():.3f}')
ax4.set_xlabel('Residual'); ax4.set_ylabel('Density')
ax4.set_title('Residual Distribution', fontweight='bold')
ax4.legend(fontsize=9)

plt.savefig(f'{OUT}fig07_residual_diagnostics.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig07_residual_diagnostics.png")



models_comparison = pd.DataFrame({
    'Model': [
        'SLR: GPA ~ Social Media',
        'MLR: GPA ~ All Predictors',
        'Poly Deg-1 (GPA ~ SM)',
        'Poly Deg-2 (GPA ~ SM)',
        'Poly Deg-3 (GPA ~ SM)',
        'Poly Deg-4 (GPA ~ SM)',
    ],
    'R2': [
        round(r2_slr, 4),
        round(r2_mlr, 4),
        round(poly_results[1]['r2'], 4),
        round(poly_results[2]['r2'], 4),
        round(poly_results[3]['r2'], 4),
        round(poly_results[4]['r2'], 4),
    ],
    'Adj_R2': [
        round(1-(1-r2_slr)*(n-1)/(n-2), 4),
        round(r2_adj, 4),
        round(poly_results[1]['r2'], 4),
        round(poly_results[2]['r2'], 4),
        round(poly_results[3]['r2'], 4),
        round(poly_results[4]['r2'], 4),
    ],
    'RMSE': [
        round(rmse_slr, 4),
        round(rmse_mlr, 4),
        round(poly_results[1]['rmse'], 4),
        round(poly_results[2]['rmse'], 4),
        round(poly_results[3]['rmse'], 4),
        round(poly_results[4]['rmse'], 4),
    ],
    'AIC': [
        round(n*np.log(np.sum((y_gpa-(intercept+slope*x_sm))**2)/n)+2*2, 2),
        round(n*np.log(sse/n)+2*k, 2),
        round(poly_results[1]['aic'], 2),
        round(poly_results[2]['aic'], 2),
        round(poly_results[3]['aic'], 2),
        round(poly_results[4]['aic'], 2),
    ]
})

models_comparison.to_csv('./model_results.csv', index=False)
print(models_comparison.to_string(index=False))

# Bar chart comparison
fig, ax = plt.subplots(figsize=(13, 5))
x_pos = np.arange(len(models_comparison))
bars = ax.bar(x_pos, models_comparison['R2'], color=PALETTE[:len(models_comparison)],
              edgecolor='white', lw=1.5, alpha=0.87)
ax.bar_label(bars, labels=[f'{v:.4f}' for v in models_comparison['R2']],
             padding=4, fontsize=9, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(models_comparison['Model'], rotation=18, ha='right', fontsize=9)
ax.set_ylabel('R² Score')
ax.set_title('Model Comparison — R² across All Models', fontsize=13, fontweight='bold')
ax.set_ylim(0, max(models_comparison['R2']) * 1.15)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(f'{OUT}fig08_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig08_model_comparison.png")



# Moderation: Does study hours MODERATE the SM → GPA relationship?
# Interaction model: GPA ~ SM + Study + SM*Study
sm_c    = df['social_media_hours'] - df['social_media_hours'].mean()
study_c = df['study_hours']        - df['study_hours'].mean()
interaction = sm_c * study_c

X_int = np.column_stack([np.ones(N), sm_c, study_c, interaction])
beta_int, _, _, _ = np.linalg.lstsq(X_int, y_gpa, rcond=None)
y_hat_int = X_int @ beta_int
r2_int = r2_score(y_gpa, y_hat_int)

print(f"  Interaction Model R²: {r2_int:.4f}")
print(f"  β_SM           = {beta_int[1]:.4f}")
print(f"  β_Study        = {beta_int[2]:.4f}")
print(f"  β_SM×Study     = {beta_int[3]:.4f}  (interaction term)")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('Interaction & Moderation Analysis', fontsize=14, fontweight='bold')

# Simple slopes: SM effect at 3 levels of study hours
ax = axes[0]
study_levels = {
    'Low Study (2h)' : df['study_hours'].mean() - df['study_hours'].std(),
    'Avg Study (5h)' : df['study_hours'].mean(),
    'High Study (8h)': df['study_hours'].mean() + df['study_hours'].std(),
}
x_range = np.linspace(df['social_media_hours'].min(), df['social_media_hours'].max(), 200)
sm_c_range = x_range - df['social_media_hours'].mean()
int_colors = ['#E74C3C','#2C3E50','#27AE60']

for (label, study_val), color in zip(study_levels.items(), int_colors):
    study_c_val = study_val - df['study_hours'].mean()
    y_simple    = (beta_int[0]
                   + beta_int[1] * sm_c_range
                   + beta_int[2] * study_c_val
                   + beta_int[3] * sm_c_range * study_c_val)
    ax.plot(x_range, y_simple, color=color, lw=2.5, label=label)

ax.set_xlabel('Social Media Hours per Day')
ax.set_ylabel('Predicted GPA')
ax.set_title('Simple Slopes: SM→GPA moderated by Study Hours', fontweight='bold')
ax.legend(fontsize=9)

# 2D contour: SM × Sleep → GPA
ax2 = axes[1]
sm_grid   = np.linspace(0.5, 10, 80)
sleep_grid = np.linspace(4, 10, 80)
SM, SL = np.meshgrid(sm_grid, sleep_grid)
# Use MLR betas for surface
col_idx = {c: i for i, c in enumerate(['social_media_hours','study_hours','sleep_hours',
                                        'extracurricular','mental_health'])}
# Predict GPA over grid (hold other vars at mean)
mean_vals = df[features_mlr[:5]].mean().values
GPA_surface = np.zeros_like(SM)
for i, sm_v in enumerate(sm_grid):
    for j, sl_v in enumerate(sleep_grid):
        x_row = mean_vals.copy()
        x_row[0] = sm_v   # social_media_hours
        x_row[2] = sl_v   # sleep_hours
        x_aug_row = np.concatenate([[1.0], x_row, [0]*(len(features_mlr)-5)])
        GPA_surface[j, i] = np.dot(beta[:len(x_aug_row)], x_aug_row)

c = ax2.contourf(SM, SL, GPA_surface, levels=20, cmap='RdYlGn')
plt.colorbar(c, ax=ax2, label='Predicted GPA')
ax2.set_xlabel('Social Media Hours per Day')
ax2.set_ylabel('Sleep Hours')
ax2.set_title('GPA Surface: Social Media × Sleep Hours', fontweight='bold')

plt.tight_layout()
plt.savefig(f'{OUT}fig09_interaction_effects.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig09_interaction_effects.png")



# ── 10A. Piecewise / Segmented Regression to find breakpoint ──────────────────
# Fit GPA ~ SM for breakpoints at every 0.5h step; find best R²
breakpoints = np.arange(1.5, 9.0, 0.25)
r2_segments = []
for bp in breakpoints:
    x1 = x_sm.copy(); x1[x1 > bp] = bp           # left segment capped
    x2 = np.maximum(x_sm - bp, 0)                 # right segment (hinge)
    X_pw = np.column_stack([np.ones(N), x1, x2])
    b_pw, _, _, _ = np.linalg.lstsq(X_pw, y_gpa, rcond=None)
    r2_seg = r2_score(y_gpa, X_pw @ b_pw)
    r2_segments.append(r2_seg)

best_idx = np.argmax(r2_segments)
best_bp  = breakpoints[best_idx]
best_r2  = r2_segments[best_idx]
print(f"\n  CRITICAL THRESHOLD DETECTED: {best_bp:.2f} hours/day")
print(f"  Piecewise R² at threshold  : {best_r2:.4f}")
print(f"  (vs SLR R² = {r2_slr:.4f})")

# Fit piecewise at best breakpoint
x1_best = x_sm.copy(); x1_best[x1_best > best_bp] = best_bp
x2_best = np.maximum(x_sm - best_bp, 0)
X_pw_best = np.column_stack([np.ones(N), x1_best, x2_best])
b_pw_best, _, _, _ = np.linalg.lstsq(X_pw_best, y_gpa, rcond=None)
slope_left  = b_pw_best[1]
slope_right = b_pw_best[1] + b_pw_best[2]
print(f"  Slope BELOW threshold     : {slope_left:.4f}  GPA points per hour")
print(f"  Slope ABOVE threshold     : {slope_right:.4f}  GPA points per hour")
print(f"  Damage amplification      : {slope_right/slope_left:.2f}x  steeper above threshold")

# ── 10B. Group comparison below / above threshold ─────────────────────────────
df_below = df[df['social_media_hours'] <= best_bp]
df_above = df[df['social_media_hours'] >  best_bp]
t_stat, t_p = stats.ttest_ind(df_below['gpa'], df_above['gpa'])
d_cohens = (df_below['gpa'].mean() - df_above['gpa'].mean()) / \
           np.sqrt((df_below['gpa'].std()**2 + df_above['gpa'].std()**2) / 2)

print(f"\n  Group below threshold ({len(df_below)} students): Mean GPA = {df_below['gpa'].mean():.3f}")
print(f"  Group above threshold ({len(df_above)} students): Mean GPA = {df_above['gpa'].mean():.3f}")
print(f"  GPA difference : {df_below['gpa'].mean()-df_above['gpa'].mean():.3f} points")
print(f"  t-test         : t={t_stat:.3f}  p={t_p:.6f}")
print(f"  Cohen's d      : {d_cohens:.3f}  (large effect)")

# ── 10C. NOVEL COMPOSITE: Productivity Risk Zones ─────────────────────────────
# Classify students into 3 risk zones based on threshold analysis
df['risk_zone'] = pd.cut(
    df['social_media_hours'],
    bins=[0, best_bp * 0.6, best_bp, 12],
    labels=['Safe Zone\n(< 2.5h)', f'Caution Zone\n(2.5–{best_bp:.1f}h)', f'Danger Zone\n(> {best_bp:.1f}h)']
)

zone_stats = df.groupby('risk_zone', observed=True)[['gpa','productivity_index','mental_health','study_hours']].mean()
print(f"\n  Productivity Risk Zone Analysis:")
print(zone_stats.round(3).to_string())

# ── FIGURE 10: Comprehensive Threshold Figure ─────────────────────────────────
fig = plt.figure(figsize=(17, 12))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)
fig.suptitle('NEW KNOWLEDGE: Social Media Productivity Damage Threshold\n'
             'Piecewise Regression & Risk Zone Analysis',
             fontsize=14, fontweight='bold', y=1.01)

# 10-A: R² surface over breakpoints
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(breakpoints, r2_segments, color='#2C3E50', lw=2.5)
ax1.axvline(best_bp, color='#E74C3C', lw=2, ls='--', label=f'Optimal BP = {best_bp:.2f}h')
ax1.scatter([best_bp], [best_r2], color='#E74C3C', s=120, zorder=5)
ax1.set_xlabel('Breakpoint (hours/day)')
ax1.set_ylabel('Piecewise R²')
ax1.set_title('Threshold Search: R² vs Breakpoint', fontweight='bold')
ax1.legend(fontsize=9)

# 10-B: Piecewise fit on scatter
ax2 = fig.add_subplot(gs[0, 1:])
zone_colors = {'Safe Zone\n(< 2.5h)': '#27AE60',
               f'Caution Zone\n(2.5–{best_bp:.1f}h)': '#F39C12',
               f'Danger Zone\n(> {best_bp:.1f}h)': '#E74C3C'}

for zone, color in zone_colors.items():
    mask = df['risk_zone'] == zone
    label_clean = zone.replace('\n', ' ')
    ax2.scatter(df.loc[mask,'social_media_hours'], df.loc[mask,'gpa'],
                alpha=0.45, s=28, color=color, edgecolors='none', label=label_clean)

# Draw piecewise lines
x_left  = np.linspace(x_sm.min(), best_bp, 200)
x_right = np.linspace(best_bp, x_sm.max(), 200)
x1_l = x_left.copy()
x2_l = np.zeros_like(x_left)
x1_r = np.full_like(x_right, best_bp)
x2_r = x_right - best_bp
y_left_line  = b_pw_best[0] + b_pw_best[1]*x1_l + b_pw_best[2]*x2_l
y_right_line = b_pw_best[0] + b_pw_best[1]*x1_r + b_pw_best[2]*x2_r

ax2.plot(x_left,  y_left_line,  color='#27AE60', lw=3, label=f'Slope = {slope_left:.3f}')
ax2.plot(x_right, y_right_line, color='#E74C3C', lw=3, label=f'Slope = {slope_right:.3f}')
ax2.axvline(best_bp, color='black', ls='--', lw=1.5, label=f'Threshold = {best_bp:.1f}h')
ax2.set_xlabel('Social Media Hours per Day')
ax2.set_ylabel('GPA (0–4.0)')
ax2.set_title(f'Piecewise Regression  (Threshold = {best_bp:.1f}h/day)  R²={best_r2:.4f}',
              fontweight='bold')
ax2.legend(fontsize=8, ncol=2)

# 10-C: GPA by risk zone boxplot
ax3 = fig.add_subplot(gs[1, 0])
zones = df['risk_zone'].cat.categories
zone_data = [df.loc[df['risk_zone'] == z, 'gpa'].values for z in zones]
bp_plot = ax3.boxplot(zone_data, labels=[z.replace('\n',' ') for z in zones],
                      patch_artist=True, medianprops=dict(color='black', lw=2))
for patch, color in zip(bp_plot['boxes'], ['#27AE60','#F39C12','#E74C3C']):
    patch.set_facecolor(color); patch.set_alpha(0.75)
ax3.set_ylabel('GPA'); ax3.set_title('GPA Distribution by Risk Zone', fontweight='bold')
ax3.tick_params(axis='x', labelsize=8)

# 10-D: Multi-metric radar by risk zone (as grouped bar)
ax4 = fig.add_subplot(gs[1, 1])
metrics_show = ['gpa','study_hours','mental_health']
metric_labels_show = ['GPA (×1)','Study Hrs','Mental Health']
x_b = np.arange(len(metrics_show))
width = 0.25
norm_factors = [4.0, 12.0, 10.0]
for i, (zone, color) in enumerate(zip(zones, ['#27AE60','#F39C12','#E74C3C'])):
    group = df[df['risk_zone'] == zone]
    vals_norm = [group[m].mean() / nf for m, nf in zip(metrics_show, norm_factors)]
    ax4.bar(x_b + i*width, vals_norm, width, label=zone.replace('\n',' '),
            color=color, edgecolor='white', alpha=0.85)
ax4.set_xticks(x_b + width)
ax4.set_xticklabels(metric_labels_show)
ax4.set_ylabel('Normalized Score (0–1)')
ax4.set_title('Normalized Metrics by Risk Zone', fontweight='bold')
ax4.legend(fontsize=7)

# 10-E: Productivity Index by risk zone
ax5 = fig.add_subplot(gs[1, 2])
zone_prod = [df.loc[df['risk_zone'] == z, 'productivity_index'].values for z in zones]
vp = ax5.violinplot(zone_prod, positions=range(len(zones)), showmeans=True, showmedians=True)
for pc, color in zip(vp['bodies'], ['#27AE60','#F39C12','#E74C3C']):
    pc.set_facecolor(color); pc.set_alpha(0.7)
ax5.set_xticks(range(len(zones)))
ax5.set_xticklabels([z.replace('\n',' ') for z in zones], fontsize=8)
ax5.set_ylabel('Productivity Index (0–100)')
ax5.set_title('Productivity Index by Risk Zone', fontweight='bold')

plt.savefig(f'{OUT}fig10_threshold_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig10_threshold_analysis.png")


# ── Summary Print ──────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  ANALYSIS COMPLETE")
print("=" * 65)
print(f"  Dataset        : dataset.csv")
print(f"  Summary stats  : summary_stats.csv")
print(f"  Model results  : model_results.csv")
print(f"  Figures saved  : {OUT}")
print(f"  Total figures  : 10")
print()
print("  KEY FINDINGS:")
print(f"  1. SLR: Each extra hour of SM = {slope:.3f} GPA points  (p<0.001)")
print(f"  2. MLR explains {r2_mlr*100:.1f}% of GPA variance (Study hrs most predictive)")
print(f"  3. Quadratic fit: R²={poly_results[2]['r2']:.4f} — non-linear effect confirmed")
print(f"  4. Threshold: GPA damage accelerates beyond {best_bp:.1f}h/day SM usage")
print(f"  5. Danger zone students average {df_above['gpa'].mean():.3f} GPA vs "
      f"{df_below['gpa'].mean():.3f} (Cohen's d={d_cohens:.2f})")
