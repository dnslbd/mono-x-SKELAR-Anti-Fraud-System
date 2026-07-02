#!/usr/bin/env python3
"""
Fraud Detection Pipeline
CB + LGB + XGB + MLP Bagging & CV, Stacking, Pseudo-labeling
"""
import pandas as pd
import numpy as np
import warnings
import gc
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')
pd.options.mode.chained_assignment = None
np.random.seed(42)


def reduce_mem(df):
    for c in df.select_dtypes(include=['float64']).columns:
        df[c] = df[c].astype('float32')
    for c in df.select_dtypes(include=['int64']).columns:
        if df[c].max() < 2147483647 and df[c].min() > -2147483648:
            df[c] = df[c].astype('int32')
    return df


def dedup(df):
    return df.loc[:, ~df.columns.duplicated()]


def smerge(l, r, on, how='left'):
    return dedup(l.merge(r, on=on, how=how))


def te_cv(tr_df, te_df, col, tgt, sm=50):
    gm = tr_df[tgt].mean()
    tr_e = pd.Series(np.zeros(len(tr_df)), index=tr_df.index, dtype='float32')
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for ti, vi in skf.split(tr_df, tr_df[tgt]):
        s = tr_df.iloc[ti].groupby(col)[tgt].agg(['mean', 'count'])
        v = (s['mean'] * s['count'] + gm * sm) / (s['count'] + sm)
        tr_e.iloc[vi] = tr_df.iloc[vi][col].map(v).fillna(gm).astype('float32')
    s = tr_df.groupby(col)[tgt].agg(['mean', 'count'])
    v = (s['mean'] * s['count'] + gm * sm) / (s['count'] + sm)
    te_e = te_df[col].map(v).fillna(gm).astype('float32')
    return tr_e, te_e


# ============================================================
# VECTORIZED GRAPH FEATURES
# ============================================================
def create_graph_features_fast(train_users, train_trans, test_trans):
    """Vectorized graph features — no Python loops."""
    print("   Building graph features (vectorized)...")

    fraud_set = set(train_users[train_users['is_fraud'] == 1]['id_user'])

    # All transactions (train + test)
    all_trans = pd.concat([
        train_trans[['id_user', 'card_mask_hash']],
        test_trans[['id_user', 'card_mask_hash']]
    ]).drop_duplicates()

    # Card stats
    card_user_count = all_trans.groupby('card_mask_hash')['id_user'].nunique().reset_index(name='card_n_users')

    # Mark fraud users in transactions
    all_trans['is_fraud_user'] = all_trans['id_user'].isin(fraud_set).astype('int8')

    # Per card: how many fraud users use this card
    card_fraud = all_trans.groupby('card_mask_hash')['is_fraud_user'].sum().reset_index(name='card_fraud_users')
    card_fraud = card_fraud.merge(card_user_count, on='card_mask_hash')
    card_fraud['card_fraud_rate'] = (card_fraud['card_fraud_users'] / card_fraud['card_n_users']).astype('float32')

    # Join back to transactions
    all_trans = all_trans.merge(card_fraud, on='card_mask_hash', how='left')

    # For each user: subtract self from card stats
    # If user is fraud, subtract 1 from card_fraud_users for their cards
    all_trans['adj_fraud'] = all_trans['card_fraud_users'] - all_trans['is_fraud_user']
    all_trans['adj_users'] = all_trans['card_n_users'] - 1  # exclude self
    all_trans['adj_fraud_rate'] = (all_trans['adj_fraud'] / all_trans['adj_users'].replace(0, 1)).astype('float32')

    # Aggregate per user
    graph = all_trans.groupby('id_user').agg(
        max_card_sharing=('card_n_users', 'max'),
        mean_card_sharing=('card_n_users', 'mean'),
        max_card_fraud_rate=('adj_fraud_rate', 'max'),
        mean_card_fraud_rate=('adj_fraud_rate', 'mean'),
        sum_fraud_neighbors=('adj_fraud', 'sum'),
        n_shared_cards=('card_n_users', lambda x: (x > 1).sum()),
        max_fraud_on_card=('adj_fraud', 'max'),
    ).reset_index()

    graph['has_fraud_neighbor'] = (graph['sum_fraud_neighbors'] > 0).astype('int8')
    graph['shared_card_ratio'] = (
        graph['n_shared_cards'] /
        all_trans.groupby('id_user').size().reindex(graph['id_user']).values
    ).astype('float32')

    # 2-hop: пользователи у которых сосед имеет fraud-соседа
    user_to_cards = all_trans.groupby('id_user')['card_mask_hash'].apply(set)
    card_to_users = all_trans.groupby('card_mask_hash')['id_user'].apply(set)
    hop1_fraud = set(graph[graph['has_fraud_neighbor'] == 1]['id_user'])
    hop1_cards = all_trans[all_trans['id_user'].isin(hop1_fraud)]['card_mask_hash'].unique()
    hop2_users = set(all_trans[all_trans['card_mask_hash'].isin(hop1_cards)]['id_user']) - fraud_set - hop1_fraud
    graph['is_2hop_neighbor'] = graph['id_user'].isin(hop2_users).astype('int8')

    # Payment country network — сколько fraud-пользователей используют ту же payment_country
    if 'payment_country' in train_trans.columns:
        all_pay = pd.concat([
            train_trans[['id_user', 'payment_country']],
            test_trans[['id_user', 'payment_country']]
        ]).dropna().drop_duplicates()
        all_pay['is_fraud_user'] = all_pay['id_user'].isin(fraud_set).astype('int8')
        pc_fraud = all_pay.groupby('payment_country')['is_fraud_user'].agg(['sum', 'count'])
        pc_fraud['pc_fraud_rate'] = (pc_fraud['sum'] / pc_fraud['count'].replace(0, 1)).astype('float32')
        top_pc = all_pay.groupby('id_user')['payment_country'].agg(
            lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'unk'
        )
        graph['top_pc_fraud_rate'] = graph['id_user'].map(top_pc).map(
            pc_fraud['pc_fraud_rate']
        ).fillna(0).astype('float32')

    print(f"   Graph: {graph.shape[1]} features, fraud neighbors: {(graph['has_fraud_neighbor'] > 0).sum()}, "
          f"2-hop: {graph['is_2hop_neighbor'].sum()}")
    return graph


# ============================================================
# FEATURE ENGINEERING
# ============================================================
def create_features(u_df, t_df):
    u = u_df.copy()
    t = t_df.copy()
    u['timestamp_reg'] = pd.to_datetime(u['timestamp_reg'], format='ISO8601', utc=True)
    t['timestamp_tr'] = pd.to_datetime(t['timestamp_tr'], format='ISO8601', utc=True)

    u['reg_hour'] = u['timestamp_reg'].dt.hour
    u['reg_dow'] = u['timestamp_reg'].dt.dayofweek
    u['reg_night'] = (u['reg_hour'] < 6).astype('int8')
    u['reg_month'] = u['timestamp_reg'].dt.month
    u['email_local'] = u['email'].str.split('@').str[0].str.lower()
    u['email_domain'] = u['email'].str.split('@').str[1].str.lower()
    u['email_local_len'] = u['email_local'].str.len().fillna(0)
    u['email_digit_ratio'] = (
        u['email_local'].str.count(r'\d').fillna(0) / u['email_local_len'].replace(0, 1)
    ).astype('float32')
    # domain_freq and country_freq are computed outside on train only (see after create_features calls)
    _free_domains = {
        'gmail', 'yahoo', 'hotmail', 'outlook', 'protonmail', 'icloud', 'mail',
        'temp-mail', 'guerrillamail', 'mailinator', 'yopmail', 'throwam',
        'sharklasers', 'dispostable', 'maildrop', 'trashmail', 'fakeinbox',
        'yandex', 'ukr', 'meta', 'i', 'me'
    }
    u['email_domain_root'] = u['email_domain'].str.split('.').str[0]
    u['is_free_email'] = u['email_domain_root'].isin(_free_domains).astype('int8')
    u['is_disposable'] = u['email_domain_root'].isin({
        'temp-mail', 'guerrillamail', 'mailinator', 'yopmail', 'throwam',
        'sharklasers', 'dispostable', 'maildrop', 'trashmail', 'fakeinbox'
    }).astype('int8')
    u['reg_weekend'] = (u['reg_dow'] >= 5).astype('int8')
    u['email_name'] = u['email_local'].str.replace(r'[^a-z]', ' ', regex=True).str.strip()

    a = t.groupby('id_user')['amount'].agg(['count', 'mean', 'max', 'min', 'sum', 'std'])
    a.columns = ['n_tr', 'amt_mean', 'amt_max', 'amt_min', 'amt_sum', 'amt_std']
    a['amt_std'] = a['amt_std'].fillna(0)
    a['amt_range'] = a['amt_max'] - a['amt_min']
    a['amt_cv'] = (a['amt_std'] / a['amt_mean'].replace(0, 1)).astype('float32')
    u = u.join(a, on='id_user')
    t['is_round100'] = (t['amount'] % 100 == 0).astype('int8')
    t['is_round1000'] = (t['amount'] % 1000 == 0).astype('int8')
    u['round100_rate'] = u['id_user'].map(t.groupby('id_user')['is_round100'].mean()).fillna(0).astype('float32')
    u['round1000_rate'] = u['id_user'].map(t.groupby('id_user')['is_round1000'].mean()).fillna(0).astype('float32')

    u['n_fail'] = u['id_user'].map(t[t['status'] == 'fail'].groupby('id_user').size()).fillna(0)
    u['n_success'] = u['id_user'].map(t[t['status'] == 'success'].groupby('id_user').size()).fillna(0)
    u['fail_rate'] = (u['n_fail'] / u['n_tr'].replace(0, 1)).astype('float32')

    for e in ['antifraud', 'fraud', 'cvv error', '3ds error', 'do not honor', 'card problem',
              'insufficient funds error']:
        u[f'err_{e}'] = u['id_user'].map(t[t['error_group'] == e].groupby('id_user').size()).fillna(0)
    u['n_fraud_err'] = u['err_fraud'] + u['err_antifraud']
    u['fraud_err_rate'] = (u['n_fraud_err'] / u['n_tr'].replace(0, 1)).astype('float32')
    u['fr_of_fail'] = (u['err_fraud'] / u['n_fail'].replace(0, 1)).astype('float32')
    u['af_of_fail'] = (u['err_antifraud'] / u['n_fail'].replace(0, 1)).astype('float32')
    u['has_fraud_err'] = (u['n_fraud_err'] > 0).astype('int8')
    u['n_err_types'] = sum([
        (u[f'err_{e}'] > 0).astype('int8')
        for e in ['antifraud', 'fraud', 'cvv error', '3ds error', 'do not honor', 'card problem']
    ])
    u['security_errors'] = u['err_antifraud'] + u['err_fraud'] + u['err_cvv error'] + u['err_3ds error']
    u['security_ratio'] = (u['security_errors'] / u['n_fail'].replace(0, 1)).astype('float32')

    for tt in ['card_init', 'card_recurring', 'google-pay']:
        u[f'tt_{tt}'] = u['id_user'].map(t[t['transaction_type'] == tt].groupby('id_user').size()).fillna(0)
    u['init_rate'] = (u['tt_card_init'] / u['n_tr'].replace(0, 1)).astype('float32')
    init_t = t[t['transaction_type'] == 'card_init']
    if len(init_t) > 0:
        u['init_n'] = u['id_user'].map(init_t.groupby('id_user').size()).fillna(0)
        u['init_fail'] = u['id_user'].map(init_t[init_t['status'] == 'fail'].groupby('id_user').size()).fillna(0)
        u['init_fail_rate'] = (u['init_fail'] / u['init_n'].replace(0, 1)).astype('float32')
    else:
        u['init_n'] = 0
        u['init_fail'] = 0
        u['init_fail_rate'] = 0

    ca = t.groupby('id_user').agg(
        n_cards=('card_mask_hash', 'nunique'),
        n_ccountries=('card_country', 'nunique'),
        n_ctypes=('card_type', 'nunique')
    ).reset_index()
    u = smerge(u, ca, on='id_user')
    u['cards_per_tr'] = (u['n_cards'] / u['n_tr'].replace(0, 1)).astype('float32')
    u['fails_per_card'] = (u['n_fail'] / u['n_cards'].replace(0, 1)).astype('float32')
    for ct in ['PREPAID', 'NONE', 'CREDIT']:
        u[f'ct_{ct}'] = u['id_user'].map(t[t['card_type'] == ct].groupby('id_user').size()).fillna(0)
    u['has_none'] = (u['ct_NONE'] > 0).astype('int8')
    u['prepaid_rate'] = (u['ct_PREPAID'] / u['n_tr'].replace(0, 1)).astype('float32')
    u['n_curr'] = u['id_user'].map(t.groupby('id_user')['currency'].nunique()).fillna(0)

    # Card brand features
    u['n_brands'] = u['id_user'].map(t.groupby('id_user')['card_brand'].nunique()).fillna(0)
    for brand in ['VISA', 'MASTERCARD', 'AMEX', 'MAESTRO']:
        u[f'brand_{brand}'] = u['id_user'].map(
            t[t['card_brand'] == brand].groupby('id_user').size()
        ).fillna(0)
    top_brand = t.groupby('id_user')['card_brand'].agg(
        lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'OTHER'
    )
    u['top_brand'] = u['id_user'].map(top_brand).fillna('OTHER')

    tr_r = t[['id_user', 'card_country', 'payment_country']].merge(
        u[['id_user', 'reg_country']].drop_duplicates(), on='id_user', how='left'
    )
    tr_r['mm_rc'] = (tr_r['reg_country'] != tr_r['card_country']).astype('int8')
    tr_r['mm_rp'] = (tr_r['reg_country'] != tr_r['payment_country']).astype('int8')
    tr_r['mm_cp'] = (tr_r['card_country'] != tr_r['payment_country']).astype('int8')
    mm = tr_r.groupby('id_user')[['mm_rc', 'mm_rp', 'mm_cp']].mean().astype('float32')
    mm.columns = ['mm_rc_rate', 'mm_rp_rate', 'mm_cp_rate']
    u = u.join(mm, on='id_user')
    del tr_r
    gc.collect()
    u['has_mm'] = (u['mm_rc_rate'] > 0).astype('int8')

    t['tr_h'] = t['timestamp_tr'].dt.hour
    t['tr_night'] = (t['tr_h'] < 6).astype('int8')
    t['tr_weekend'] = (t['timestamp_tr'].dt.dayofweek >= 5).astype('int8')
    ta = t.groupby('id_user').agg(
        h_mean=('tr_h', 'mean'),
        h_std=('tr_h', 'std'),
        night_rate=('tr_night', 'mean'),
        weekend_rate=('tr_weekend', 'mean'),
        first_tr=('timestamp_tr', 'min'),
        last_tr=('timestamp_tr', 'max'),
        n_days=('timestamp_tr', lambda x: x.dt.date.nunique())
    )
    ta['h_std'] = ta['h_std'].fillna(0)
    u = u.join(ta, on='id_user')
    u['reg_to_first'] = (u['first_tr'] - u['timestamp_reg']).dt.total_seconds() / 3600
    u['span'] = (u['last_tr'] - u['first_tr']).dt.total_seconds() / 3600
    u['fast_first'] = (u['reg_to_first'] < 1).astype('int8')
    u['tr_per_day'] = (u['n_tr'] / u['n_days'].replace(0, 1)).astype('float32')
    u['n_tr_per_hour'] = (u['n_tr'] / u['span'].replace(0, 1)).astype('float32')

    tr_reg = t[['id_user', 'timestamp_tr', 'status', 'card_mask_hash', 'amount']].merge(
        u[['id_user', 'timestamp_reg']].drop_duplicates(), on='id_user', how='left'
    )
    tr_reg['hrs'] = (tr_reg['timestamp_tr'] - tr_reg['timestamp_reg']).dt.total_seconds() / 3600
    for wn, hrs in [('1h', 1), ('6h', 6), ('24h', 24), ('72h', 72)]:
        w = tr_reg[tr_reg['hrs'] <= hrs]
        if len(w) > 0:
            wg = w.groupby('id_user').agg(
                n=('status', 'count'),
                fail=('status', lambda x: (x == 'fail').sum()),
                cards=('card_mask_hash', 'nunique'),
                amt_sum=('amount', 'sum'),
                amt_max=('amount', 'max'),
            )
            wg.columns = [f'w{wn}_{c}' for c in ['n', 'fail', 'cards', 'amt_sum', 'amt_max']]
            wg[f'w{wn}_fr'] = (wg[f'w{wn}_fail'] / wg[f'w{wn}_n'].replace(0, 1)).astype('float32')
            u = u.join(wg, on='id_user')
        for c in [f'w{wn}_n', f'w{wn}_fail', f'w{wn}_cards', f'w{wn}_fr', f'w{wn}_amt_sum', f'w{wn}_amt_max']:
            if c not in u.columns:
                u[c] = 0
    del tr_reg
    gc.collect()

    t_s = t.sort_values(['id_user', 'timestamp_tr'])
    td = t_s.groupby('id_user')['timestamp_tr'].diff().dt.total_seconds() / 3600
    ia = td.groupby(t_s['id_user']).agg(['mean', 'std', 'min', 'median'])
    ia.columns = ['int_mean', 'int_std', 'int_min', 'int_med']
    ia['int_std'] = ia['int_std'].fillna(0)
    u = u.join(ia, on='id_user')
    u['has_burst'] = (u['int_min'] < 0.05).astype('int8')

    # Sequence
    is_fail = (t_s['status'] == 'fail').astype(int)
    sg = (is_fail != is_fail.groupby(t_s['id_user']).shift()).cumsum()
    sl = is_fail.groupby([t_s['id_user'], sg]).cumsum()
    u['max_fail_streak'] = u['id_user'].map(sl.groupby(t_s['id_user']).max()).fillna(0)

    # Status entropy — чем выше, тем хаотичнее паттерн fail/success
    def _entropy(x):
        p = x.value_counts(normalize=True)
        return float(-(p * np.log2(p + 1e-9)).sum())
    status_ent = t_s.groupby('id_user')['status'].apply(_entropy)
    u['status_entropy'] = u['id_user'].map(status_ent).fillna(0).astype('float32')

    # Error type entropy
    err_ent = t_s[t_s['error_group'].notna()].groupby('id_user')['error_group'].apply(_entropy)
    u['error_entropy'] = u['id_user'].map(err_ent).fillna(0).astype('float32')

    # Card switching rate: how often card changes between consecutive transactions
    card_shift = t_s.groupby('id_user')['card_mask_hash'].apply(
        lambda x: (x != x.shift()).sum() - 1
    ).clip(lower=0)
    u['card_switches'] = u['id_user'].map(card_shift).fillna(0)
    u['card_switch_rate'] = (u['card_switches'] / u['n_tr'].replace(0, 1)).astype('float32')

    # Holders
    ht = t[t['card_holder'].notna()]
    if len(ht) > 0:
        u['n_holders'] = u['id_user'].map(ht.groupby('id_user')['card_holder'].nunique()).fillna(0)
        top_h = ht.groupby('id_user')['card_holder'].agg(
            lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else ''
        )
        u['top_holder'] = u['id_user'].map(top_h).fillna('')
    else:
        u['n_holders'] = 0
        u['top_holder'] = ''
    u['holders_per_card'] = (u['n_holders'] / u['n_cards'].replace(0, 1)).astype('float32')
    u['multi_holders'] = (u['n_holders'] > 1).astype('int8')

    # Name match vectorized
    en = u['email_name'].str.split()
    th = u['top_holder'].str.lower().str.split()

    def _name_score(pair):
        ep, hp = pair
        if not isinstance(ep, list) or not isinstance(hp, list):
            return 0.0
        es = {p for p in ep if len(p) >= 2}
        hs = {p for p in hp if len(p) >= 2}
        if not es or not hs:
            return 0.0
        return len(es & hs) / len(es)

    scores = np.array(list(map(_name_score, zip(en, th))), dtype='float32')
    u['name_match'] = scores
    u['no_name_match'] = (scores == 0).astype('int8')

    u['a_fail_sum'] = u['id_user'].map(t[t['status'] == 'fail'].groupby('id_user')['amount'].sum()).fillna(0)
    u['fail_amt_ratio'] = (u['a_fail_sum'] / u['amt_sum'].replace(0, 1)).astype('float32')

    u['fail_x_cards'] = (u['fail_rate'] * u['n_cards']).astype('float32')
    u['fraud_x_cards'] = (u['n_fraud_err'] * u['n_cards']).astype('int32')
    u['cards_x_holders'] = (u['n_cards'] * u['n_holders']).astype('int32')
    u['init_x_fail'] = (u['init_rate'] * u['fail_rate']).astype('float32')
    u['mm_x_fraud'] = (u['mm_rc_rate'] * u['n_fraud_err']).astype('float32')
    u['streak_x_cards'] = (u['max_fail_streak'] * u['n_cards']).astype('float32')
    u['shared_x_fail'] = (
        (u.get('max_card_sharing', 0) * u['fail_rate']).astype('float32')
        if 'max_card_sharing' in u.columns else 0
    )
    u['none_x_fail'] = (u['has_none'] * u['fail_rate']).astype('float32')

    # card_init в чужой стране — сильный сигнал фрода
    init_foreign = t[t['transaction_type'] == 'card_init'].merge(
        u[['id_user', 'reg_country']].drop_duplicates(), on='id_user', how='left'
    )
    init_foreign['is_foreign_init'] = (
        init_foreign['reg_country'] != init_foreign['card_country']
    ).astype('int8')
    u['foreign_init_rate'] = u['id_user'].map(
        init_foreign.groupby('id_user')['is_foreign_init'].mean()
    ).fillna(0).astype('float32')
    u['n_foreign_init'] = u['id_user'].map(
        init_foreign.groupby('id_user')['is_foreign_init'].sum()
    ).fillna(0)

    u['risk_score'] = (
        u['has_fraud_err'] * 3 + u['has_mm'] * 2 + (u['n_cards'] > 3).astype(int) * 2 +
        u['multi_holders'] * 2 + (u['fail_rate'] > 0.5).astype(int) * 2 + u['fast_first'] +
        u['no_name_match'] + u['has_none'] * 2 + (u['max_fail_streak'] > 3).astype(int)
    ).astype('int8')

    drop = ['timestamp_reg', 'email', 'email_local', 'email_domain', 'email_domain_root', 'email_name', 'top_holder', 'first_tr', 'last_tr']
    u.drop(columns=[c for c in drop if c in u.columns], inplace=True)
    num = u.select_dtypes(include=[np.number]).columns
    u[num] = u[num].fillna(0)
    for c in ['gender', 'traffic_type', 'reg_country']:
        u[c] = u[c].fillna('unknown').astype(str)
    return reduce_mem(dedup(u))


# ============================================================
print("=" * 60)
print("Fraud Detection Pipeline — CB+LGB+XGB+MLP Ensemble")
print("=" * 60)

print("\n1. Loading...")
train_users = pd.read_csv('train_users.csv')
test_users = pd.read_csv('test_users.csv')
train_trans = pd.read_csv('train_transactions.csv')
test_trans = pd.read_csv('test_transactions.csv')
print(f"Fraud rate: {train_users['is_fraud'].mean():.4f}")

print("\n2. Graph features...")
graph = create_graph_features_fast(train_users, train_trans, test_trans)

print("\n3. Base features...")
train = create_features(train_users, train_trans)
test = create_features(test_users, test_trans)

# Frequency encoding computed on train only, then mapped to test (no leakage)
_domain_vc = train_users['email'].str.split('@').str[1].str.lower().value_counts()
_country_vc = train_users['reg_country'].value_counts()
train['domain_freq'] = train_users['email'].str.split('@').str[1].str.lower().map(_domain_vc).fillna(0).values
test['domain_freq'] = test_users['email'].str.split('@').str[1].str.lower().map(_domain_vc).fillna(0).values
train['country_freq'] = train_users['reg_country'].map(_country_vc).fillna(0).values
test['country_freq'] = test_users['reg_country'].map(_country_vc).fillna(0).values

# Amount percentile by card_country — computed from train_trans only
_cc_amt_median = train_trans.groupby('card_country')['amount'].median()
_cc_amt_std = train_trans.groupby('card_country')['amount'].std().fillna(1)
_train_top_cc = train_trans.groupby('id_user')['card_country'].agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'unk')
_test_top_cc  = test_trans.groupby('id_user')['card_country'].agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'unk')
train['_top_cc'] = train['id_user'].map(_train_top_cc).fillna('unk')
test['_top_cc']  = test['id_user'].map(_test_top_cc).fillna('unk')
train['amt_vs_cc_median'] = ((train['amt_mean'] - train['_top_cc'].map(_cc_amt_median).fillna(0)) /
                              train['_top_cc'].map(_cc_amt_std).fillna(1)).astype('float32')
test['amt_vs_cc_median']  = ((test['amt_mean'] - test['_top_cc'].map(_cc_amt_median).fillna(0)) /
                              test['_top_cc'].map(_cc_amt_std).fillna(1)).astype('float32')
train.drop(columns=['_top_cc'], inplace=True)
test.drop(columns=['_top_cc'], inplace=True)

train = smerge(train, graph, on='id_user')
test = smerge(test, graph, on='id_user')
for c in graph.columns:
    if c != 'id_user':
        if c in train.columns:
            train[c] = train[c].fillna(0)
        if c in test.columns:
            test[c] = test[c].fillna(0)

print("\n4. Target encoding...")
for col in ['reg_country', 'traffic_type', 'gender']:
    tr_e, te_e = te_cv(train[[col, 'is_fraud']], test[[col]], col, 'is_fraud')
    train[f'{col}_te'] = tr_e
    test[f'{col}_te'] = te_e
train['_ed'] = train_users['email'].str.split('@').str[1].str.lower()
test['_ed'] = test_users['email'].str.split('@').str[1].str.lower()
tr_e, te_e = te_cv(
    pd.DataFrame({'ed': train['_ed'], 'is_fraud': train['is_fraud']}),
    pd.DataFrame({'ed': test['_ed']}),
    'ed', 'is_fraud', sm=30
)
train['domain_te'] = tr_e
test['domain_te'] = te_e
train.drop(columns=['_ed'], inplace=True)
test.drop(columns=['_ed'], inplace=True)

# Card country TE
top_cc_tr = train_trans.groupby('id_user')['card_country'].agg(
    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'unk')
top_cc_te = test_trans.groupby('id_user')['card_country'].agg(
    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'unk')
train['_cc'] = train['id_user'].map(top_cc_tr).fillna('unk')
test['_cc'] = test['id_user'].map(top_cc_te).fillna('unk')
tr_e, te_e = te_cv(
    pd.DataFrame({'cc': train['_cc'], 'is_fraud': train['is_fraud']}),
    pd.DataFrame({'cc': test['_cc']}),
    'cc', 'is_fraud', sm=30
)
train['cc_te'] = tr_e
test['cc_te'] = te_e
train.drop(columns=['_cc'], inplace=True)
test.drop(columns=['_cc'], inplace=True)

# Card brand TE
tr_e, te_e = te_cv(
    pd.DataFrame({'brand': train['top_brand'].fillna('OTHER'), 'is_fraud': train['is_fraud']}),
    pd.DataFrame({'brand': test['top_brand'].fillna('OTHER')}),
    'brand', 'is_fraud', sm=20
)
train['brand_te'] = tr_e
test['brand_te'] = te_e
train.drop(columns=['top_brand'], inplace=True)
test.drop(columns=['top_brand'], inplace=True)

# Payment country TE (top payment country per user)
top_pc_tr = train_trans.groupby('id_user')['payment_country'].agg(
    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'unk')
top_pc_te = test_trans.groupby('id_user')['payment_country'].agg(
    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'unk')
train['_pc'] = train['id_user'].map(top_pc_tr).fillna('unk')
test['_pc'] = test['id_user'].map(top_pc_te).fillna('unk')
tr_e, te_e = te_cv(
    pd.DataFrame({'pc': train['_pc'], 'is_fraud': train['is_fraud']}),
    pd.DataFrame({'pc': test['_pc']}),
    'pc', 'is_fraud', sm=30
)
train['pc_te'] = tr_e
test['pc_te'] = te_e
train.drop(columns=['_pc'], inplace=True)
test.drop(columns=['_pc'], inplace=True)

# Top currency TE
top_cur_tr = train_trans.groupby('id_user')['currency'].agg(
    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'unk')
top_cur_te = test_trans.groupby('id_user')['currency'].agg(
    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'unk')
train['_cur'] = train['id_user'].map(top_cur_tr).fillna('unk')
test['_cur'] = test['id_user'].map(top_cur_te).fillna('unk')
tr_e, te_e = te_cv(
    pd.DataFrame({'cur': train['_cur'], 'is_fraud': train['is_fraud']}),
    pd.DataFrame({'cur': test['_cur']}),
    'cur', 'is_fraud', sm=30
)
train['cur_te'] = tr_e
test['cur_te'] = te_e
train.drop(columns=['_cur'], inplace=True)
test.drop(columns=['_cur'], inplace=True)

# Interaction TE: traffic_type x reg_country
train['_tt_rc'] = train['traffic_type'] + '_' + train['reg_country']
test['_tt_rc'] = test['traffic_type'] + '_' + test['reg_country']
tr_e, te_e = te_cv(
    pd.DataFrame({'tt_rc': train['_tt_rc'], 'is_fraud': train['is_fraud']}),
    pd.DataFrame({'tt_rc': test['_tt_rc']}),
    'tt_rc', 'is_fraud', sm=20
)
train['tt_rc_te'] = tr_e
test['tt_rc_te'] = te_e
train.drop(columns=['_tt_rc'], inplace=True)
test.drop(columns=['_tt_rc'], inplace=True)

# Interaction TE: card_brand x reg_country
_top_brand_tr = train_trans.groupby('id_user')['card_brand'].agg(
    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'OTHER')
_top_brand_te = test_trans.groupby('id_user')['card_brand'].agg(
    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'OTHER')
train['_br_rc'] = train['id_user'].map(_top_brand_tr).fillna('OTHER') + '_' + train['reg_country']
test['_br_rc']  = test['id_user'].map(_top_brand_te).fillna('OTHER') + '_' + test['reg_country']
tr_e, te_e = te_cv(
    pd.DataFrame({'br_rc': train['_br_rc'], 'is_fraud': train['is_fraud']}),
    pd.DataFrame({'br_rc': test['_br_rc']}),
    'br_rc', 'is_fraud', sm=15
)
train['br_rc_te'] = tr_e
test['br_rc_te'] = te_e
train.drop(columns=['_br_rc'], inplace=True)
test.drop(columns=['_br_rc'], inplace=True)

del train_trans, test_trans
gc.collect()

print("\n5. Prepare...")
y = train['is_fraud']
test_ids = test['id_user']
exclude = {'id_user', 'is_fraud'}
fcols = sorted((set(train.columns) - exclude) & set(test.columns))
X = dedup(train[fcols])
fcols = X.columns.tolist()
X_test = dedup(test[fcols])
cats = [c for c in ['gender', 'traffic_type', 'reg_country'] if c in fcols]
cat_idx = [fcols.index(c) for c in cats]

X_lgb = X.copy()
X_test_lgb = X_test.copy()
for c in cats:
    le = LabelEncoder()
    combined = pd.concat([X_lgb[c], X_test_lgb[c]]).astype(str)
    le.fit(combined)
    X_lgb[c] = le.transform(X_lgb[c].astype(str))
    X_test_lgb[c] = le.transform(X_test_lgb[c].astype(str))

fraud_idx = np.where(y == 1)[0]
clean_idx = np.where(y == 0)[0]
print(f"Features: {len(fcols)}")

# ============================================================
# 6. CB BAGGING
# ============================================================
print("\n6. CatBoost Bagging...")
configs_cb = [(2, 15, [42, 123, 777]), (3, 15, [42, 456])]
test_cb_bag = np.zeros(len(X_test))
oof_cb_bag = np.zeros(len(X))
oof_cnt_cb = np.zeros(len(X), dtype='int32')
total_cb = 0
for R, NB, SEEDS in configs_cb:
    for seed in SEEDS:
        ns = min(len(fraud_idx) * R, len(clean_idx))
        for bag in range(NB):
            np.random.seed(seed + bag)
            sc = np.random.choice(clean_idx, size=ns, replace=False)
            bi = np.concatenate([fraud_idx, sc])
            Xb, yb = X.iloc[bi], y.iloc[bi]
            tr, vl = train_test_split(np.arange(len(bi)), test_size=0.2, stratify=yb, random_state=seed + bag)
            cb = CatBoostClassifier(
                iterations=1500, learning_rate=0.05, depth=7, l2_leaf_reg=5, min_data_in_leaf=20,
                cat_features=cat_idx, eval_metric='F1', early_stopping_rounds=80, verbose=0,
                random_seed=seed + bag
            )
            cb.fit(Xb.iloc[tr], yb.iloc[tr], eval_set=(Xb.iloc[vl], yb.iloc[vl]))
            vi = bi[vl]
            oof_cb_bag[vi] += cb.predict_proba(X.iloc[vi])[:, 1]
            oof_cnt_cb[vi] += 1
            test_cb_bag += cb.predict_proba(X_test)[:, 1]
            total_cb += 1
            del cb
            gc.collect()
        print(f"   R={R},S={seed}: done")
test_cb_bag /= total_cb
m_cb = oof_cnt_cb > 0
oof_cb_bag[m_cb] /= oof_cnt_cb[m_cb]
print(f"   CB: {total_cb} models")

# ============================================================
# 7. LGB BAGGING
# ============================================================
print("\n7. LightGBM Bagging...")
configs_lgb = [(2, 10, [42, 123]), (3, 10, [42])]
test_lgb_bag = np.zeros(len(X_test))
oof_lgb_bag = np.zeros(len(X))
oof_cnt_lgb = np.zeros(len(X), dtype='int32')
total_lgb = 0
for R, NB, SEEDS in configs_lgb:
    for seed in SEEDS:
        ns = min(len(fraud_idx) * R, len(clean_idx))
        for bag in range(NB):
            np.random.seed(seed + bag)
            sc = np.random.choice(clean_idx, size=ns, replace=False)
            bi = np.concatenate([fraud_idx, sc])
            Xb_l, yb = X_lgb.iloc[bi], y.iloc[bi]
            tr, vl = train_test_split(np.arange(len(bi)), test_size=0.2, stratify=yb, random_state=seed + bag)
            lgb_m = LGBMClassifier(
                n_estimators=1500, learning_rate=0.05, max_depth=7, num_leaves=63,
                min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=5, random_state=seed + bag, verbose=-1, n_jobs=-1
            )
            lgb_m.fit(Xb_l.iloc[tr], yb.iloc[tr], eval_set=[(Xb_l.iloc[vl], yb.iloc[vl])],
                      callbacks=[early_stopping(80), log_evaluation(0)])
            vi = bi[vl]
            oof_lgb_bag[vi] += lgb_m.predict_proba(X_lgb.iloc[vi])[:, 1]
            oof_cnt_lgb[vi] += 1
            test_lgb_bag += lgb_m.predict_proba(X_test_lgb)[:, 1]
            total_lgb += 1
            del lgb_m
            gc.collect()
        print(f"   R={R},S={seed}: done")
test_lgb_bag /= total_lgb
m_lgb = oof_cnt_lgb > 0
oof_lgb_bag[m_lgb] /= oof_cnt_lgb[m_lgb]
print(f"   LGB: {total_lgb} models")

# ============================================================
# 7.5. XGB BAGGING
# ============================================================
print("\n7.5. XGBoost Bagging...")
configs_xgb = [(2, 10, [42, 123]), (3, 10, [42])]
test_xgb_bag = np.zeros(len(X_test))
oof_xgb_bag = np.zeros(len(X))
oof_cnt_xgb = np.zeros(len(X), dtype='int32')
total_xgb = 0
for R, NB, SEEDS in configs_xgb:
    for seed in SEEDS:
        ns = min(len(fraud_idx) * R, len(clean_idx))
        for bag in range(NB):
            np.random.seed(seed + bag)
            sc = np.random.choice(clean_idx, size=ns, replace=False)
            bi = np.concatenate([fraud_idx, sc])
            Xb_x, yb = X_lgb.iloc[bi], y.iloc[bi]
            tr, vl = train_test_split(np.arange(len(bi)), test_size=0.2, stratify=yb, random_state=seed + bag)
            spw_bag = (yb.iloc[tr] == 0).sum() / max((yb.iloc[tr] == 1).sum(), 1)
            xgb_m = XGBClassifier(
                n_estimators=1500, learning_rate=0.05, max_depth=6, min_child_weight=20,
                subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=5,
                scale_pos_weight=spw_bag, eval_metric='logloss', early_stopping_rounds=80,
                random_state=seed + bag, verbosity=0, n_jobs=-1
            )
            xgb_m.fit(Xb_x.iloc[tr], yb.iloc[tr],
                      eval_set=[(Xb_x.iloc[vl], yb.iloc[vl])], verbose=False)
            vi = bi[vl]
            oof_xgb_bag[vi] += xgb_m.predict_proba(X_lgb.iloc[vi])[:, 1]
            oof_cnt_xgb[vi] += 1
            test_xgb_bag += xgb_m.predict_proba(X_test_lgb)[:, 1]
            total_xgb += 1
            del xgb_m
            gc.collect()
        print(f"   R={R},S={seed}: done")
test_xgb_bag /= total_xgb
m_xgb = oof_cnt_xgb > 0
oof_xgb_bag[m_xgb] /= oof_cnt_xgb[m_xgb]
print(f"   XGB: {total_xgb} models")

# ============================================================
# 8. CV MODELS (full data, for gap filling)
# ============================================================
print("\n8. CV models...")
N_FOLDS = 5
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
oof_cb_cv  = np.zeros(len(X))
oof_lgb_cv = np.zeros(len(X))
oof_xgb_cv = np.zeros(len(X))
oof_mlp_cv = np.zeros(len(X))
test_cb_cv  = np.zeros(len(X_test))
test_lgb_cv = np.zeros(len(X_test))
test_xgb_cv = np.zeros(len(X_test))
test_mlp_cv = np.zeros(len(X_test))
spw = (len(y) - sum(y)) / max(sum(y), 1)

for fold, (tr, vl) in enumerate(skf.split(X, y)):
    cb = CatBoostClassifier(
        iterations=3000, learning_rate=0.02, depth=7, l2_leaf_reg=5, min_data_in_leaf=50,
        scale_pos_weight=spw, cat_features=cat_idx, eval_metric='F1', early_stopping_rounds=200,
        verbose=0, random_seed=42 + fold
    )
    cb.fit(X.iloc[tr], y.iloc[tr], eval_set=(X.iloc[vl], y.iloc[vl]))
    oof_cb_cv[vl] = cb.predict_proba(X.iloc[vl])[:, 1]
    test_cb_cv += cb.predict_proba(X_test)[:, 1] / N_FOLDS
    del cb
    gc.collect()
    lgb_m = LGBMClassifier(
        n_estimators=3000, learning_rate=0.02, max_depth=7, num_leaves=63, min_child_samples=50,
        scale_pos_weight=spw, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=5,
        random_state=42 + fold, verbose=-1, n_jobs=-1
    )
    lgb_m.fit(X_lgb.iloc[tr], y.iloc[tr], eval_set=[(X_lgb.iloc[vl], y.iloc[vl])],
              callbacks=[early_stopping(200), log_evaluation(0)])
    oof_lgb_cv[vl] = lgb_m.predict_proba(X_lgb.iloc[vl])[:, 1]
    test_lgb_cv += lgb_m.predict_proba(X_test_lgb)[:, 1] / N_FOLDS
    del lgb_m
    gc.collect()
    xgb_m = XGBClassifier(
        n_estimators=3000, learning_rate=0.02, max_depth=6, min_child_weight=50,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=5,
        scale_pos_weight=spw, eval_metric='logloss', early_stopping_rounds=200,
        random_state=42 + fold, verbosity=0, n_jobs=-1
    )
    xgb_m.fit(X_lgb.iloc[tr], y.iloc[tr],
              eval_set=[(X_lgb.iloc[vl], y.iloc[vl])], verbose=False)
    oof_xgb_cv[vl] = xgb_m.predict_proba(X_lgb.iloc[vl])[:, 1]
    test_xgb_cv += xgb_m.predict_proba(X_test_lgb)[:, 1] / N_FOLDS
    del xgb_m
    gc.collect()
    # MLP: scaler fit только на train-фолде — нет leakage через нормализацию
    _fold_scaler = StandardScaler()
    Xs_tr = np.nan_to_num(_fold_scaler.fit_transform(X_lgb.iloc[tr]))
    Xs_vl = np.nan_to_num(_fold_scaler.transform(X_lgb.iloc[vl]))
    Xs_te = np.nan_to_num(_fold_scaler.transform(X_test_lgb))
    # Oversample fraud для MLP (не поддерживает class_weight)
    _y_tr = y.iloc[tr].values
    _fraud_idx_mlp = np.where(_y_tr == 1)[0]
    _repeat = int(round((len(_y_tr) - len(_fraud_idx_mlp)) / max(len(_fraud_idx_mlp), 1))) - 1
    if _repeat > 0:
        Xs_tr_mlp = np.vstack([Xs_tr, np.tile(Xs_tr[_fraud_idx_mlp], (_repeat, 1))])
        y_tr_mlp  = np.concatenate([_y_tr, np.tile(_y_tr[_fraud_idx_mlp], _repeat)])
    else:
        Xs_tr_mlp, y_tr_mlp = Xs_tr, _y_tr
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64), activation='relu', solver='adam',
        alpha=1e-3, batch_size=512, max_iter=200, random_state=42 + fold,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=15, verbose=False
    )
    mlp.fit(Xs_tr_mlp, y_tr_mlp)
    oof_mlp_cv[vl] = mlp.predict_proba(Xs_vl)[:, 1]
    test_mlp_cv += mlp.predict_proba(Xs_te)[:, 1] / N_FOLDS
    del mlp, _fold_scaler, Xs_tr, Xs_vl, Xs_te
    gc.collect()
    print(f"   Fold {fold + 1}")

# ============================================================
# 9. STACKING
# ============================================================
print("\n9. Stacking...")
# Fill bag gaps with CV
oof_cb_f = oof_cb_bag.copy()
oof_cb_f[~m_cb] = oof_cb_cv[~m_cb]
oof_lgb_f = oof_lgb_bag.copy()
oof_lgb_f[~m_lgb] = oof_lgb_cv[~m_lgb]
oof_xgb_f = oof_xgb_bag.copy()
oof_xgb_f[~m_xgb] = oof_xgb_cv[~m_xgb]

meta_tr = np.column_stack([oof_cb_f, oof_cb_cv, oof_lgb_f, oof_lgb_cv, oof_xgb_f, oof_xgb_cv, oof_mlp_cv])
meta_te = np.column_stack([test_cb_bag, test_cb_cv, test_lgb_bag, test_lgb_cv, test_xgb_bag, test_xgb_cv, test_mlp_cv])

oof_meta = np.zeros(len(y))
test_meta = np.zeros(len(X_test))
for fold, (ti, vi) in enumerate(StratifiedKFold(5, shuffle=True, random_state=123).split(meta_tr, y)):
    meta_cb = CatBoostClassifier(iterations=300, depth=3, learning_rate=0.05, verbose=0, random_seed=123 + fold)
    meta_cb.fit(meta_tr[ti], y.iloc[ti])
    oof_meta[vi] = meta_cb.predict_proba(meta_tr[vi])[:, 1]
    test_meta += meta_cb.predict_proba(meta_te)[:, 1] / 5
    del meta_cb

# ============================================================
# 10. PSEUDO-LABELING
# ============================================================
print("\n10. Pseudo-labeling...")
PSEUDO_HIGH = 0.85  # confident fraud
PSEUDO_LOW  = 0.04  # confident clean

pseudo_mask = (test_meta >= PSEUDO_HIGH) | (test_meta <= PSEUDO_LOW)
pseudo_labels = (test_meta[pseudo_mask] >= PSEUDO_HIGH).astype(int)
print(f"   Pseudo samples: {pseudo_mask.sum()} "
      f"(fraud={pseudo_labels.sum()}, clean={(pseudo_labels==0).sum()})")

if pseudo_mask.sum() > 0:
    X_pseudo    = pd.concat([X,     X_test.iloc[pseudo_mask].reset_index(drop=True)], ignore_index=True)
    X_lgb_pseudo = pd.concat([X_lgb, X_test_lgb.iloc[pseudo_mask].reset_index(drop=True)], ignore_index=True)
    y_pseudo    = pd.concat([y, pd.Series(pseudo_labels)], ignore_index=True)

    skf_ps = StratifiedKFold(n_splits=5, shuffle=True, random_state=77)
    oof_cb_ps  = np.zeros(len(X_pseudo))
    oof_lgb_ps = np.zeros(len(X_pseudo))
    oof_xgb_ps = np.zeros(len(X_pseudo))
    oof_mlp_ps = np.zeros(len(X_pseudo))
    test_cb_ps  = np.zeros(len(X_test))
    test_lgb_ps = np.zeros(len(X_test))
    test_xgb_ps = np.zeros(len(X_test))
    test_mlp_ps = np.zeros(len(X_test))
    spw_ps = (len(y_pseudo) - y_pseudo.sum()) / max(y_pseudo.sum(), 1)

    for fold, (tr, vl) in enumerate(skf_ps.split(X_pseudo, y_pseudo)):
        cb = CatBoostClassifier(
            iterations=3000, learning_rate=0.02, depth=7, l2_leaf_reg=5, min_data_in_leaf=50,
            scale_pos_weight=spw_ps, cat_features=cat_idx, eval_metric='F1',
            early_stopping_rounds=200, verbose=0, random_seed=77 + fold
        )
        cb.fit(X_pseudo.iloc[tr], y_pseudo.iloc[tr], eval_set=(X_pseudo.iloc[vl], y_pseudo.iloc[vl]))
        oof_cb_ps[vl] = cb.predict_proba(X_pseudo.iloc[vl])[:, 1]
        test_cb_ps += cb.predict_proba(X_test)[:, 1] / 5
        del cb; gc.collect()

        lgb_m = LGBMClassifier(
            n_estimators=3000, learning_rate=0.02, max_depth=7, num_leaves=63, min_child_samples=50,
            scale_pos_weight=spw_ps, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=5,
            random_state=77 + fold, verbose=-1, n_jobs=-1
        )
        lgb_m.fit(X_lgb_pseudo.iloc[tr], y_pseudo.iloc[tr],
                  eval_set=[(X_lgb_pseudo.iloc[vl], y_pseudo.iloc[vl])],
                  callbacks=[early_stopping(200), log_evaluation(0)])
        oof_lgb_ps[vl] = lgb_m.predict_proba(X_lgb_pseudo.iloc[vl])[:, 1]
        test_lgb_ps += lgb_m.predict_proba(X_test_lgb)[:, 1] / 5
        del lgb_m; gc.collect()

        xgb_m = XGBClassifier(
            n_estimators=3000, learning_rate=0.02, max_depth=6, min_child_weight=50,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=5,
            scale_pos_weight=spw_ps, eval_metric='logloss', early_stopping_rounds=200,
            random_state=77 + fold, verbosity=0, n_jobs=-1
        )
        xgb_m.fit(X_lgb_pseudo.iloc[tr], y_pseudo.iloc[tr],
                  eval_set=[(X_lgb_pseudo.iloc[vl], y_pseudo.iloc[vl])], verbose=False)
        oof_xgb_ps[vl] = xgb_m.predict_proba(X_lgb_pseudo.iloc[vl])[:, 1]
        test_xgb_ps += xgb_m.predict_proba(X_test_lgb)[:, 1] / 5
        del xgb_m; gc.collect()
        _ps_scaler = StandardScaler()
        Xs_ps_tr = np.nan_to_num(_ps_scaler.fit_transform(X_lgb_pseudo.iloc[tr]))
        Xs_ps_vl = np.nan_to_num(_ps_scaler.transform(X_lgb_pseudo.iloc[vl]))
        Xs_ps_te = np.nan_to_num(_ps_scaler.transform(X_test_lgb))
        _y_ps_tr = y_pseudo.iloc[tr].values
        _fraud_ps = np.where(_y_ps_tr == 1)[0]
        _rep_ps = int(round((len(_y_ps_tr) - len(_fraud_ps)) / max(len(_fraud_ps), 1))) - 1
        if _rep_ps > 0:
            Xs_ps_tr_mlp = np.vstack([Xs_ps_tr, np.tile(Xs_ps_tr[_fraud_ps], (_rep_ps, 1))])
            y_ps_tr_mlp  = np.concatenate([_y_ps_tr, np.tile(_y_ps_tr[_fraud_ps], _rep_ps)])
        else:
            Xs_ps_tr_mlp, y_ps_tr_mlp = Xs_ps_tr, _y_ps_tr
        mlp_ps = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64), activation='relu', solver='adam',
            alpha=1e-3, batch_size=512, max_iter=200, random_state=77 + fold,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=15, verbose=False
        )
        mlp_ps.fit(Xs_ps_tr_mlp, y_ps_tr_mlp)
        oof_mlp_ps[vl] = mlp_ps.predict_proba(Xs_ps_vl)[:, 1]
        test_mlp_ps += mlp_ps.predict_proba(Xs_ps_te)[:, 1] / 5
        del mlp_ps, _ps_scaler, Xs_ps_tr, Xs_ps_vl, Xs_ps_te; gc.collect()
        print(f"   PS Fold {fold + 1}")

    # OOF для pseudo — только оригинальный train (первые len(X) строк)
    oof_cb_ps  = oof_cb_ps[:len(X)]
    oof_lgb_ps = oof_lgb_ps[:len(X)]
    oof_xgb_ps = oof_xgb_ps[:len(X)]
    oof_mlp_ps = oof_mlp_ps[:len(X)]

    # Pseudo meta: все оригинальные OOFs + pseudo CV OOFs (включая MLP)
    meta_tr_ps = np.column_stack([meta_tr, oof_cb_ps, oof_lgb_ps, oof_xgb_ps, oof_mlp_ps])
    meta_te_ps = np.column_stack([meta_te, test_cb_ps, test_lgb_ps, test_xgb_ps, test_mlp_ps])

    oof_meta_ps = np.zeros(len(y))
    test_meta_ps = np.zeros(len(X_test))
    for fold, (ti, vi) in enumerate(StratifiedKFold(5, shuffle=True, random_state=99).split(meta_tr_ps, y)):
        meta_cb = CatBoostClassifier(iterations=300, depth=3, learning_rate=0.05, verbose=0, random_seed=99 + fold)
        meta_cb.fit(meta_tr_ps[ti], y.iloc[ti])
        oof_meta_ps[vi] = meta_cb.predict_proba(meta_tr_ps[vi])[:, 1]
        test_meta_ps += meta_cb.predict_proba(meta_te_ps)[:, 1] / 5
        del meta_cb

    bf, bt = 0, 0.5
    for t in np.arange(0.05, 0.95, 0.002):
        f = f1_score(y, (oof_meta_ps >= t).astype(int))
        if f > bf:
            bf, bt = f, t
    print(f"   Pseudo stack OOF F1={bf:.4f} @ t={bt:.3f}")

    # Сравнить с текущим oof_meta
    cur_bf = 0
    for t in np.arange(0.05, 0.95, 0.002):
        f = f1_score(y, (oof_meta >= t).astype(int))
        if f > cur_bf:
            cur_bf = f
    if bf > cur_bf:
        oof_meta  = oof_meta_ps
        test_meta = test_meta_ps
        print(f"   Pseudo stack better ({bf:.4f} > {cur_bf:.4f}), using it")
    else:
        print(f"   Original stack kept ({cur_bf:.4f} >= {bf:.4f})")

# ============================================================
# 11. THRESHOLD
# ============================================================
print("\n11. Threshold...")
# Note: oof_meta / test_meta may have been replaced by pseudo-labeled version above

# Test all approaches — results stores (best_f1, best_threshold, test_preds, oof_preds)
results = {}
for name, oof, test_p in [
    ('stack', oof_meta, test_meta),
    ('cb_bag', oof_cb_f, test_cb_bag),
    ('lgb_bag', oof_lgb_f, test_lgb_bag),
    ('xgb_bag', oof_xgb_f, test_xgb_bag),
    ('cb_cv', oof_cb_cv, test_cb_cv),
    ('lgb_cv', oof_lgb_cv, test_lgb_cv),
    ('xgb_cv', oof_xgb_cv, test_xgb_cv),
    ('mlp_cv', oof_mlp_cv, test_mlp_cv),
]:
    bf, bt = 0, 0.5
    for t in np.arange(0.05, 0.95, 0.002):
        f = f1_score(y, (oof >= t).astype(int))
        if f > bf:
            bf, bt = f, t
    results[name] = (bf, bt, test_p, oof)
    print(f"   {name}: F1={bf:.4f} @ t={bt:.3f}")

# Blend stack + direct (precompute direct once)
w = 1 / 7
direct_oof = w*(oof_cb_f + oof_cb_cv + oof_lgb_f + oof_lgb_cv + oof_xgb_f + oof_xgb_cv + oof_mlp_cv)
direct_test = w*(test_cb_bag + test_cb_cv + test_lgb_bag + test_lgb_cv + test_xgb_bag + test_xgb_cv + test_mlp_cv)
for alpha in np.arange(0.3, 1.0, 0.05):
    blend_oof = alpha * oof_meta + (1 - alpha) * direct_oof
    blend_test = alpha * test_meta + (1 - alpha) * direct_test
    bf, bt = 0, 0.5
    for t in np.arange(0.05, 0.95, 0.005):
        f = f1_score(y, (blend_oof >= t).astype(int))
        if f > bf:
            bf, bt = f, t
    key = f'blend_a{alpha:.2f}'
    results[key] = (bf, bt, blend_test, blend_oof)

best_name = max(results, key=lambda k: results[k][0])
best_f1, best_t_oof, final_test, best_oof = results[best_name]
print(f"\n   BEST: {best_name}, F1={best_f1:.4f} @ t={best_t_oof:.3f} (OOF)")

# Cross-validated threshold — оптимизируем на 4/5 OOF, проверяем на 1/5
cv_thresholds = []
skf_t = StratifiedKFold(5, shuffle=True, random_state=55)
for ti, vi in skf_t.split(best_oof, y):
    bf, bt = 0, 0.5
    for t in np.arange(0.05, 0.95, 0.002):
        f = f1_score(y.iloc[ti], (best_oof[ti] >= t).astype(int))
        if f > bf:
            bf, bt = f, t
    cv_thresholds.append(bt)
best_t = float(np.mean(cv_thresholds))
print(f"   CV threshold: {best_t:.3f} (OOF threshold was {best_t_oof:.3f})")
print(classification_report(y, (best_oof >= best_t).astype(int), digits=4))

# ============================================================
# 12. SUBMISSION
# ============================================================
print("\n12. Submission...")
test_pred = (final_test >= best_t).astype(int)
sub = pd.DataFrame({'id_user': test_ids, 'is_fraud': test_pred})
sub.to_csv('submission.csv', index=False)
sub_p = pd.DataFrame({'id_user': test_ids, 'prob': final_test, 'is_fraud': test_pred})
sub_p.to_csv('submission_probs.csv', index=False)
print(f"Rows: {len(sub)}, Fraud: {sub['is_fraud'].sum()} ({sub['is_fraud'].mean():.4f})")
h = final_test >= 0.7
m = (final_test >= 0.3) & (final_test < 0.7)
l = final_test < 0.3
print(f"Auto-block: {h.sum()} ({h.sum() / len(final_test) * 100:.1f}%)")
print(f"Manual review: {m.sum()} ({m.sum() / len(final_test) * 100:.1f}%)")
print(f"Pass: {l.sum()} ({l.sum() / len(final_test) * 100:.1f}%)")
print("\nDONE!")
