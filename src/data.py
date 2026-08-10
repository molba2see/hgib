import os
import torch
import random
import numpy as np
import json
from collections import defaultdict
from torch.utils.data import Dataset, DataLoader 
from loguru import logger


class BPRDataset(Dataset):
    def __init__(self, buy_interactions, n_items):
        self.buy_interactions = {int(k):set(v) for k,v in buy_interactions.items()}
        self.all_items = set(range(1, n_items+1))
        self.users = list(self.buy_interactions.keys())
        self.total_samples = []
        
        for user in self.users:
            for pos_item in self.buy_interactions[user]:
                self.total_samples.append((user, pos_item))
                
    def __len__(self):
        return len(self.total_samples)

    def __getitem__(self, idx):
        user, pos_item = self.total_samples[idx]
        neg_candidates = list(self.all_items - self.buy_interactions[user])
        neg_item = random.choice(neg_candidates)
        
        return torch.tensor(user, dtype=torch.long), torch.tensor(pos_item, dtype=torch.long), torch.tensor(neg_item, dtype=torch.long)


def convert_edge(edge_list, n_users):
    # Item index starts from n_users+1
    edge_list[1] += n_users + 1
    # Add reverse item to user edges 
    edge_list = torch.cat([edge_list, edge_list.flip(0)], dim=1)
    return edge_list
    
def load_data(data_dir, dataset, device, batch_size):
    if dataset.lower() in {'link_d', 'linkd'}:
        return load_link_d(data_dir, device, batch_size)
    logger.info('Load data')
    data_dir = os.path.join(data_dir, dataset)
    
    # load data statistics
    with open(f'{data_dir}/statistics.json', 'r') as f:
        statistics = json.load(f)
        
    n_users, n_items = statistics['n_users'], statistics['n_items']
    bsg_types, tcb_types, tib_types = statistics['bsg_types'], statistics['tcb_types'], statistics['tib_types']
    trbg_types = tcb_types + tib_types
    
    # load edges
    edge_dict = dict()
    for behavior_type in ['ubg'] + bsg_types + trbg_types:
        edge_list = np.loadtxt(f'{data_dir}/{behavior_type}.txt', dtype=int)
        edge_list = torch.from_numpy(edge_list).to(device).T
        edge_dict[behavior_type] = convert_edge(edge_list, n_users)
    
    # load train/test buy interactions
    with open(f'{data_dir}/train.json', 'r') as f:
        train_buy = json.load(f)
    with open(f'{data_dir}/test.json', 'r') as f:
        test_buy = json.load(f)    
    train_dataset = BPRDataset(train_buy, n_items)
    test_dataset = BPRDataset(test_buy, n_items)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=8)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=8)
    test_gt_length = np.array([len(items) for items in test_buy.values()])
    
    data = dict()
    data['edge_dict'] = edge_dict
    data['train_loader'] = train_loader
    data['test_loader'] = test_loader
    data['train_gt'] = train_buy
    data['test_gt'] = test_buy
    data['test_gt_length'] = test_gt_length
    data.update(statistics)
    return data


def _read_link_csv(data_dir, name, usecols, nrows=None):
    import pandas as pd
    path = os.path.join(data_dir, 'link_d', name)
    # The supplied exports are UTF-8; errors='replace' keeps malformed legacy
    # text rows from breaking the graph construction.
    return pd.read_csv(path, usecols=usecols, nrows=nrows, encoding='utf-8', encoding_errors='replace')


def _encode_text(text, max_features=256):
    """Encode creator text with BGE by default, with an explicit TF-IDF option."""
    encoder = os.environ.get('HGIB_TEXT_ENCODER', 'bge').lower()
    if encoder == 'tfidf':
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=1)
        return vec.fit_transform(text).toarray().astype('float32')

    if encoder != 'bge':
        raise ValueError("HGIB_TEXT_ENCODER must be 'bge' or 'tfidf'")

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "BGE text encoding requires sentence-transformers. "
            "Run: python -m pip install -r requirements.txt"
        ) from exc

    model_name = os.environ.get('HGIB_BGE_MODEL', 'BAAI/bge-m3')
    logger.info(f'Encoding influencer text with {model_name}')
    model = SentenceTransformer(model_name, device='cpu')
    features = model.encode(
        text.tolist(), batch_size=16, show_progress_bar=True,
        normalize_embeddings=True, convert_to_numpy=True
    )
    return features.astype('float32')


def load_link_d(data_dir, device, batch_size, text_max_features=256):
    """Build a store -> influencer recommendation graph from link_d.

    Item IDs in the original HGIB code are influencer IDs here.  The returned
    dictionary intentionally follows the original loader contract so the
    existing trainer and HGIB loss can be reused.
    """
    import numpy as np
    import pandas as pd

    root = os.path.join(data_dir, 'link_d')
    info_cols = ['ambassador_id', 'biography', 'topic_categories',
                 'video_titles', 'captions', 'hashtags', 'followers',
                 'following', 'posts', 'total_views', 'avg_likes',
                 'avg_comments', 'avg_views', 'avg_upload_interval_days',
                 'posts_per_week']
    influencer = _read_link_csv(data_dir, 'influencer_data.csv', info_cols)
    influencer = influencer.dropna(subset=['ambassador_id']).drop_duplicates('ambassador_id')
    influencer_ids = set(influencer['ambassador_id'].astype(int))
    item_ids = {v: i + 1 for i, v in enumerate(sorted(influencer_ids))}

    stores = set()
    pairs = defaultdict(set)

    def add_frame(frame, behavior, store_col='store_id', amb_col='ambassador_id', max_edges=500000):
        frame = frame.dropna(subset=[store_col, amb_col])[[store_col, amb_col]]

        frame[store_col] = pd.to_numeric(frame[store_col], errors='coerce')
        frame[amb_col] = pd.to_numeric(frame[amb_col], errors='coerce')
        frame = frame.dropna()

        if len(frame) > max_edges:
            frame = frame.sample(max_edges, random_state=42)

        frame = frame.drop_duplicates()

        frame["_item"] = frame[amb_col].astype(int).map(item_ids)
        frame = frame.dropna(subset=["_item"])

        stores.update(frame[store_col].astype(int))
        pairs[behavior].update(zip(frame[store_col].astype(int),
                                frame["_item"].astype(int)))

    add_frame(_read_link_csv(data_dir, 'amb_access_history.csv', ['store_id', 'ambassador_id'], nrows=600000), 'access')
    add_frame(_read_link_csv(data_dir, 'amb_detail_history.csv', ['store_id', 'ambassador_id'], nrows=600000), 'detail')
    applications = _read_link_csv(data_dir, 'amb_application_customer.csv',
                                   ['store_id', 'ambassador_id', 'application_status', 'create_time'])
    add_frame(applications, 'application')
    add_frame(_read_link_csv(data_dir, 'amb_order_history.csv', ['store_id', 'ambassador_id']), 'order')

    # Promotion tables identify the creator by store_customer_id. Resolve it
    # through ambassador_customer because one creator can join many stores.
    ac = _read_link_csv(data_dir, 'ambassador_customer.csv', ['ambassador_id', 'store_customer_id'])
    partners = _read_link_csv(data_dir, 'promotion_partner.csv', ['store_id', 'store_customer_id'])
    partners = partners.merge(ac, on='store_customer_id', how='left')
    add_frame(partners, 'promotion', amb_col='ambassador_id')

    approved = applications[applications['application_status'].astype(str) == '1'].copy()
    approved['create_time'] = pd.to_datetime(approved['create_time'], errors='coerce')
    approved = approved.dropna(subset=['create_time', 'store_id', 'ambassador_id'])
    approved = approved[approved['ambassador_id'].astype(int).isin(item_ids)]
    approved['_item'] = approved['ambassador_id'].astype(int).map(item_ids)

    # Per-store chronological split:
    #   3+ positives: all but the last two -> train, second-last -> valid,
    #                 last -> test
    #   2 positives: first -> train, last -> test
    #   1 positive: train only (not useful for future-item evaluation)
    train_pairs, valid_pairs, test_pairs = set(), set(), set()
    for _, group in approved.sort_values('create_time').groupby('store_id'):
        group = group.drop_duplicates('_item').sort_values('create_time')
        pairs_for_store = [(int(s), int(i)) for s, i in zip(group.store_id, group._item)]
        if len(pairs_for_store) >= 3:
            train_pairs.update(pairs_for_store[:-2])
            valid_pairs.add(pairs_for_store[-2])
            test_pairs.add(pairs_for_store[-1])
        elif len(pairs_for_store) == 2:
            train_pairs.add(pairs_for_store[0])
            test_pairs.add(pairs_for_store[1])
        elif pairs_for_store:
            train_pairs.add(pairs_for_store[0])
    pairs['buy'] = train_pairs
    n_users = len(stores)
    user_map = {v: i + 1 for i, v in enumerate(sorted(stores))}

    def make_edges(values):
        edges = [(user_map[s], i) for s, i in values if s in user_map]
        if not edges:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        edge = torch.tensor(edges, dtype=torch.long, device=device).T
        return convert_edge(edge, n_users)

    # Names preserve HGIB's target-related behavior convention.
    bsg = ['access', 'detail', 'application', 'promotion', 'order', 'buy']
    tcb, tib = [], []
    for behavior in ['access', 'detail', 'application', 'promotion', 'order']:
        not_buy = pairs[behavior] - train_pairs
        inter = pairs[behavior] & train_pairs
        pairs[f'{behavior}_not_buy'] = not_buy
        pairs[f'{behavior}_buy'] = inter
        tcb.append(f'{behavior}_not_buy')
        tib.append(f'{behavior}_buy')
    all_pairs = set().union(*[pairs[b] for b in bsg])
    edges = {'ubg': make_edges(all_pairs)}
    for b in bsg + tcb + tib:
        edges[b] = make_edges(pairs[b])

    train_dict, valid_dict, test_dict = defaultdict(list), defaultdict(list), defaultdict(list)
    for s, i in train_pairs: train_dict[user_map[s]].append(i)
    for s, i in valid_pairs: valid_dict[user_map[s]].append(i)
    for s, i in test_pairs: test_dict[user_map[s]].append(i)
    # Match JSON loader semantics used by Trainer (string user keys).
    train_dict = {str(k): v for k, v in train_dict.items()}
    valid_dict = {str(k): v for k, v in valid_dict.items()}
    test_dict = {str(k): v for k, v in test_dict.items()}

    text_cols = ['biography', 'topic_categories', 'video_titles', 'captions', 'hashtags']
    text_frame = influencer.set_index(influencer['ambassador_id'].astype(int)).reindex(sorted(influencer_ids))[text_cols].fillna('').astype(str)
    # Captions can contain very long blog exports; bound each creator's text so
    # vectorization remains fast and one prolific creator cannot dominate it.
    text_frame = text_frame.apply(lambda col: col.str.slice(0, 500))
    text = text_frame.agg(' '.join, axis=1).str.slice(0, 2000)
    text_features = _encode_text(text, max_features=text_max_features)
    numeric_cols = ['followers', 'following', 'posts', 'total_views', 'avg_likes', 'avg_comments', 'avg_views', 'avg_upload_interval_days', 'posts_per_week']
    numeric = influencer.set_index(influencer['ambassador_id'].astype(int)).reindex(sorted(influencer_ids))[numeric_cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy('float32')
    numeric = np.log1p(np.maximum(numeric, 0))
    numeric = (numeric - numeric.mean(0)) / (numeric.std(0) + 1e-6)
    item_features = torch.from_numpy(np.vstack([np.zeros((1, text_features.shape[1] + numeric.shape[1]), dtype='float32'), np.hstack([text_features, numeric])])).to(device)
    user_features = torch.zeros((n_users + 1, item_features.shape[1]), device=device)
    return {'edge_dict': edges, 'train_loader': DataLoader(BPRDataset(train_dict, len(item_ids)), batch_size=batch_size, shuffle=True, num_workers=0),
            'valid_loader': DataLoader(BPRDataset(valid_dict, len(item_ids)), batch_size=batch_size, shuffle=False, num_workers=0),
            'test_loader': DataLoader(BPRDataset(test_dict, len(item_ids)), batch_size=batch_size, shuffle=False, num_workers=0),
            'train_gt': train_dict, 'valid_gt': valid_dict, 'test_gt': test_dict,
            'valid_gt_length': np.array([len(v) for v in valid_dict.values()]),
            'test_gt_length': np.array([len(v) for v in test_dict.values()]), 'n_users': n_users,
            'n_items': len(item_ids), 'bsg_types': bsg, 'tcb_types': tcb, 'tib_types': tib,
            'trbg_types': tcb + tib, 'node_features': torch.cat([user_features, item_features], 0),
            'text_feature_dim': item_features.shape[1], 'user_map': user_map, 'item_map': item_ids}
    
