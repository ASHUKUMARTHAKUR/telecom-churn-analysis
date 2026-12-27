import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix, roc_auc_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

print("1) Loading cleaned data & files...")
df = pd.read_pickle('outputs/customers_clean.pkl')
df['y'] = df['churned'].map({'Yes': 1, 'No': 0})

with open('tickets.json', 'r', encoding='utf-8') as f:
    raw_tickets = json.load(f)

# Handle nested JSON structure automatically
if isinstance(raw_tickets, list) and len(raw_tickets) > 0 and 'tickets' in raw_tickets[0]:
    cust_t = pd.DataFrame([
        {'customer_id': r['customer_id'], 'num_tickets': len(r.get('tickets', []))}
        for r in raw_tickets
    ])
    tdf = pd.json_normalize(raw_tickets, record_path='tickets', meta=['customer_id'])
else:
    tdf = pd.json_normalize(raw_tickets)
    cust_t = tdf.groupby('customer_id').size().reset_index(name='num_tickets')

# Ensure numeric ticket fields
for col in ['resolution_hours', 'sentiment']:
    if col in tdf.columns:
        tdf[col] = pd.to_numeric(tdf[col], errors='coerce')

mb = pd.read_excel('billing.xlsx', sheet_name='MonthlyBilling')
mp = pd.read_csv('model_predictions.csv')
test_df = pd.read_csv('test_customers.csv', dtype=str)
sub = pd.read_csv('sample_submission.csv')

ans = {}

print("2) Solving Part A (Q01 - Q40)...")
ans['Q01'] = len(df)
ans['Q02'] = df['y'].mean() * 100
ans['Q03'] = df.loc[df['contract'] == 'Month-to-month', 'y'].mean() * 100
ans['Q04'] = df.groupby('region')['y'].mean().idxmax()
ans['Q05'] = df.groupby('plan')['monthly_charges'].mean().idxmax()
ans['Q06'] = df['tenure_months'].mean()
ans['Q07'] = df['monthly_charges'].median()
ans['Q08'] = df['monthly_charges'].std(ddof=1)
ans['Q09'] = df['monthly_charges'].skew()

mc = df['monthly_charges'].dropna()
q1, q3 = mc.quantile(0.25), mc.quantile(0.75)
iqr = q3 - q1
ans['Q10'] = int(((mc < q1 - 1.5 * iqr) | (mc > q3 + 1.5 * iqr)).sum())

ans['Q11'] = df[['tenure_months', 'y']].corr(method='pearson').iloc[0, 1]
ans['Q12'] = df[['tenure_months', 'y']].corr(method='spearman').iloc[0, 1]
ans['Q13'] = df[['monthly_charges', 'total_charges']].corr(method='pearson').iloc[0, 1]
ans['Q14'] = df[['tenure_months', 'monthly_charges']].cov().iloc[0, 1]

reg = df[['tenure_months', 'total_charges']].dropna()
slope, intercept, _, _, _ = stats.linregress(reg['tenure_months'], reg['total_charges'])
ans['Q15'] = slope
ans['Q16'] = intercept

ans['Q17'] = df['payment_method'].value_counts().idxmax()
ans['Q18'] = (df['paperless_billing'] == 'Yes').sum() / df['paperless_billing'].notna().sum()
ans['Q19'] = df.loc[df['internet_service'] == 'Fiber optic', 'y'].mean() * 100

ans['Q20'] = cust_t['num_tickets'].mean()
ans['Q21'] = tdf['category'].value_counts().idxmax()
ans['Q22'] = tdf['resolution_hours'].mean()

t_merged = tdf.merge(df[['customer_id', 'y']], on='customer_id', how='inner')
ans['Q23'] = t_merged.loc[t_merged['y'] == 1, 'sentiment'].mean()
ans['Q24'] = t_merged.loc[t_merged['y'] == 0, 'sentiment'].mean()

ans['Q25'] = int((df['signup_date'].dt.year == 2023).sum())

# Q26 MonthlyBilling Premium in 2024-06
mb_cols = [c for c in mb.columns]
month_col = [c for c in mb_cols if 'month' in c.lower() or 'date' in c.lower()][0]
plan_col = [c for c in mb_cols if 'plan' in c.lower()][0]
active_col = [c for c in mb_cols if 'active' in c.lower() or 'cust' in c.lower()][0]
mb_m = mb[month_col].astype(str)
row_q26 = mb[(mb_m.str.contains('2024-06')) & (mb[plan_col].astype(str).str.strip().str.lower() == 'premium')]
ans['Q26'] = row_q26[active_col].iloc[0]

ans['Q27'] = df.loc[df['y'] == 1, 'cancellation_reason'].value_counts().idxmax()
ans['Q28'] = df.loc[df['y'] == 1, 'tenure_months'].mean()
ans['Q29'] = df.loc[df['senior_citizen'] == 'Yes', 'y'].mean() * 100
ans['Q30'] = df.groupby('plan')['y'].mean().idxmax()

# Q31 - Q40 (model_predictions.csv)
y_true = mp['churned'].astype(int)
y_score = mp['score'].astype(float)
y_pred = (y_score >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
ans['Q31'] = int(tn)
ans['Q32'] = int(fp)
ans['Q33'] = int(fn)
ans['Q34'] = int(tp)
ans['Q35'] = recall_score(y_true, y_pred)
ans['Q36'] = precision_score(y_true, y_pred)
ans['Q37'] = f1_score(y_true, y_pred)
ans['Q38'] = roc_auc_score(y_true, y_score)

mp['y_pred'] = y_pred
fnr_by_age = {}
for grp, gdf in mp.groupby('age_group'):
    g_tn, g_fp, g_fn, g_tp = confusion_matrix(gdf['churned'], gdf['y_pred'], labels=[0, 1]).ravel()
    fnr_by_age[grp] = g_fn / (g_fn + g_tp) if (g_fn + g_tp) > 0 else 0.0
ans['Q39'] = max(fnr_by_age, key=fnr_by_age.get)
ans['Q40'] = max(fnr_by_age.values()) - min(fnr_by_age.values())

print("3) Solving Part C (Threshold optimization)...")
best_thr, best_cost = 0.5, float('inf')
for thr in np.round(np.arange(0.01, 1.00, 0.01), 2):
    pred_t = (y_score >= thr).astype(int)
    fn_t = np.sum((y_true == 1) & (pred_t == 0))
    fp_t = np.sum((y_true == 0) & (pred_t == 1))
    cost = 500 * fn_t + 50 * fp_t
    if cost < best_cost:
        best_cost = cost
        best_thr = thr
ans['THR'] = float(best_thr)

print("4) Solving Part D (2023 Cohort Retention Curve)...")
c2023 = df[df['signup_date'].dt.year == 2023].copy()
for n in range(1, 13):
    cutoff = c2023['signup_date'] + pd.to_timedelta(n * 30, unit='D')
    retained = c2023['churn_date'].isna() | (c2023['churn_date'] >= cutoff)
    ans[f'RET_{n:02d}'] = float(retained.mean())

print("5) Preparing Ticket Features for Parts B & E...")
t_agg = tdf.groupby('customer_id').agg(
    num_tickets=('customer_id', 'count'),
    avg_ticket_sentiment=('sentiment', 'mean')
).reset_index()

features_20 = [
    'age', 'gender', 'region', 'senior_citizen', 'partner', 'dependents',
    'plan', 'contract', 'paperless_billing', 'payment_method', 'monthly_charges',
    'internet_service', 'tech_support', 'streaming_addon', 'device_protection',
    'late_payments', 'data_usage_gb', 'signup_channel', 'num_tickets', 'avg_ticket_sentiment'
]
num_cols = ['age', 'monthly_charges', 'late_payments', 'data_usage_gb', 'num_tickets', 'avg_ticket_sentiment']
cat_cols = [c for c in features_20 if c not in num_cols]

# Clean test_df consistently
for c in test_df.columns:
    test_df[c] = test_df[c].str.strip().replace(['N/A', '?', '', ' '], np.nan)
contract_map = {
    'month-to-month': 'Month-to-month', 'm2m': 'Month-to-month', 'month to month': 'Month-to-month',
    'one year': 'One year', '1 year': 'One year', '1yr': 'One year',
    'two year': 'Two year', '2 year': 'Two year', '2yr': 'Two year'
}
pay_map = {
    'electronic check': 'Electronic check', 'e-check': 'Electronic check', 'echeck': 'Electronic check',
    'credit card': 'Credit card', 'cc': 'Credit card', 'credit card (auto)': 'Credit card',
    'bank transfer': 'Bank transfer', 'bank transfer (auto)': 'Bank transfer',
    'mailed check': 'Mailed check', 'mail check': 'Mailed check'
}
test_df['contract'] = test_df['contract'].str.lower().map(contract_map)
test_df['payment_method'] = test_df['payment_method'].str.lower().map(pay_map)
for c in ['age', 'monthly_charges', 'late_payments', 'data_usage_gb']:
    test_df[c] = pd.to_numeric(test_df[c], errors='coerce')

train_ml = df[['customer_id', 'y'] + [c for c in features_20 if c not in ['num_tickets', 'avg_ticket_sentiment']]].merge(t_agg, on='customer_id', how='left')
train_ml['num_tickets'] = train_ml['num_tickets'].fillna(0)
train_ml['avg_ticket_sentiment'] = train_ml['avg_ticket_sentiment'].fillna(0)
train_ml = train_ml.dropna(subset=['y'])

test_ml = test_df[['customer_id'] + [c for c in features_20 if c not in ['num_tickets', 'avg_ticket_sentiment']]].merge(t_agg, on='customer_id', how='left')
test_ml['num_tickets'] = test_ml['num_tickets'].fillna(0)
test_ml['avg_ticket_sentiment'] = test_ml['avg_ticket_sentiment'].fillna(0)

print("6) Solving Part B (Feature Importance) & Part E (Test Predictions)...")
pre = ColumnTransformer([
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num_cols),
    ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore'))]), cat_cols)
])

clf = Pipeline([
    ('pre', pre),
    ('lr', LogisticRegression(max_iter=300, C=1.0))
])
clf.fit(train_ml[features_20], train_ml['y'].astype(int))

# Part B: rank features by max absolute standardized effect from Logistic Regression
ohe = clf.named_steps['pre'].named_transformers_['cat'].named_steps['ohe']
coefs = np.abs(clf.named_steps['lr'].coef_[0])
feat_scores = {}
idx = 0
for col in num_cols:
    feat_scores[col] = coefs[idx]
    idx += 1
for col, cats in zip(cat_cols, ohe.categories_):
    k = len(cats)
    feat_scores[col] = float(np.max(coefs[idx:idx + k]))
    idx += k

ranked_feats = sorted(feat_scores.keys(), key=lambda x: feat_scores[x], reverse=True)
for rank, feat in enumerate(ranked_feats, start=1):
    ans[f'FI_{feat}'] = rank

# Part E: predict probabilities for 50,000 test customers
probs = clf.predict_proba(test_ml[features_20])[:, 1]
for cid, p in zip(test_ml['customer_id'], probs):
    ans[f'P_{cid}'] = float(p)

print("7) Saving outputs/submission.csv ...")
sub['value'] = sub['id'].map(ans)
missing = sub['value'].isna().sum()
sub.to_csv('outputs/submission.csv', index=False)
print(f"DONE! Saved outputs/submission.csv | Shape: {sub.shape} | Missing values: {missing}")
print("\nSample Q01-Q05:", {k: ans[k] for k in ['Q01', 'Q02', 'Q03', 'Q04', 'Q05']})
print("THR:", ans['THR'])
print("RET_01..03:", {f'RET_{i:02d}': round(ans[f'RET_{i:02d}'], 4) for i in range(1, 4)})
