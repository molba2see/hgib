추천시스템 SOTA HGIB 구현 레포지토리

data/에 실제 데이터 삽입 후 process, src/main 순으로 run 할 시 완료가능

2026-08-10 02:20:24.674 | INFO     | model.trainer:print_best_test_result:97 - Best Validation Epoch: 10, HR: 0.1214, NDCG: 0.2123
2026-08-10 02:20:24.674 | INFO     | model.trainer:print_best_test_result:98 - Test Result at Best Epoch: HR: 0.3050, NDCG: 0.2957

# Hierarchical Graph Information Bottleneck for Multi-Behavior Recommendation

This is the official code for [**HGIB** (Hierarchical Graph Information Bottleneck for Multi-Behavior Recommendation)].

> 📝 RecSys 2025

## 🔬 Overview

In this project, we propose a novel model-agnostic Hierarchical Graph Information Bottleneck (HGIB) framework for multi-behavior recommendation to effectively address these challenges. Following information bottleneck principles, our framework optimizes the learning of compact yet sufficient representations that preserve essential information for target behavior prediction while eliminating task-irrelevant redundancies. To further mitigate interaction noise, we introduce a Graph Refinement Encoder (GRE) that dynamically prunes redundant edges through learnable edge dropout mechanisms. We conduct comprehensive experiments on three real-world public datasets, which demonstrate the superior effectiveness of our framework.

## 🌟 Environment Setup

### Prerequisites

The main prerequisites are listed below:

```
Python 3.9
torch
tensorboard
```

And the entire dependencies can be set up by run:

```
pip install -r requirements.txt
```

### Datasets

We provide the Taobao, Tmall and Jdata datasets in './data' folder.

| Dataset |  Users |  Items |     Views | Collects |   Carts |    Buys |
| ------- | -----: | -----: | --------: | -------: | ------: | ------: |
| Taobao  | 15,449 | 11,953 |   873,954 |        - | 195,476 |  92,180 |
| Tmall   | 41,738 | 11,953 | 1,813,498 |  221,514 |   1,996 | 255,586 |
| Jdata   | 93,334 | 24,624 | 1,681,430 |   45,613 |  49,891 | 321,883 |

Tmall and Jdata datasets are gathered from [CRGCN](https://github.com/MingshiYan/CRGCN) and Taobao dataset is gathered from [MBCGCN](https://github.com/SS-00-SS/MBCGCN).

You can run the following script for preprocessing:

```
python ./data/preprocess.py
```

#### link_d: store–influencer collaboration recommendation

The `link_d` loader treats a store as the user node and an influencer
(`ambassador_id`) as the item node.  Approved applications
(`application_status == 1`) are the target collaboration signal; access,
detail, application, promotion, and order histories are auxiliary behavior
graphs.  Influencer `biography`, categories, titles, captions, and hashtags
are encoded with `BAAI/bge-m3` and combined with creator statistics before
being projected into HGIB's initial embedding. The first run downloads the
BGE model from Hugging Face. Set `HGIB_TEXT_ENCODER=tfidf` to use the previous
lightweight representation instead.

Run it with:

```
python ./src/main.py --dataset link_d --data_dir ./data --device cpu --emb_dim 64
```

For a production run, use a CUDA device and tune `--batch_size`, `--num_epochs`,
and `--topk` for the number of candidate influencers you want to present to a
store.  The candidate-to-store and store-to-influencer ID mappings are returned
in the loader output as `item_map` and `user_map` for serving recommendations.

## 🚀 Getting Started

#### Train HGIB on the `Taobao` dataset

```python
python ./src/main.py --dataset taobao --lr 5e-4 
```

#### Train HGIB on the `Tmall` dataset

```python
python ./src/main.py --dataset tmall  --lr 5e-4 
```

#### Train HGIB on the `Jdata` dataset

```python
python ./src/main.py --dataset jdata  --lr 5e-4 --alpha 0.5
```

## ❤️ Acknowledgement

Our code is developed based on [`MuLe`](https://github.com/geonwooko/MULE).

## ✅ Cite our work

```
@inproceedings{10.1145/3705328.3748073,
author = {Zhang, Hengyu and Shen, Chunxu and Sun, Xiangguo and Tan, Jie and Tan, Yanchao and Rong, Yu and Cheng, Hong and Yi, Lingling},
title = {Hierarchical Graph Information Bottleneck for Multi-Behavior Recommendation},
year = {2025},
isbn = {9798400713644},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3705328.3748073},
doi = {10.1145/3705328.3748073},
booktitle = {Proceedings of the Nineteenth ACM Conference on Recommender Systems},
pages = {155–164},
numpages = {10},
location = {Prague, Czech Republic},
series = {RecSys '25}
}
```
