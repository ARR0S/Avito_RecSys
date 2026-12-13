"""Standalone inference for the Avito item-to-item recommendation task.

Uses the five frozen LightGBM boosters. No fitting, target construction, or
notebook execution. Features and candidate generation follow the research
notebook, with bounded joins, segment partitions and resumable checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import shutil
import sys
import zipfile
from collections import defaultdict
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from time import perf_counter

# Set thread limits before importing numeric libraries. No Colab dependency.
# --threads also controls LightGBM prediction; POLARS_MAX_THREADS can override.
if __name__ == '__main__':
    _parser = argparse.ArgumentParser(add_help=False)
    _parser.add_argument('--threads', type=int, default=2)
    _threads, _ = _parser.parse_known_args()
    os.environ.setdefault('POLARS_MAX_THREADS', str(max(1, _threads.threads)))
    os.environ.setdefault('OMP_NUM_THREADS', str(max(1, _threads.threads)))

import lightgbm as lgb
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from tqdm import tqdm

SEED = 42
US_PER_HOUR = 3_600_000_000
US_PER_DAY = 24 * US_PER_HOUR
TARGET_WINDOW = US_PER_DAY
TEST_CUTOFF = 0
K_DIAGNOSTIC = 500
REGION_UNKNOWN = -(2 ** 63)
SEGMENT = ['microcat_id', 'region_key']
QUERY_COLS = ['request_id', 'user_id', 'anchor_item_id', 'anchor_view_offset_us']
MODEL_FILES = ('seen.txt', 'discovery_view.txt', 'discovery_contact.txt', 'joint.txt', 'direct.txt')
N_SHARDS = 64
BATCH_MISSIONS = 400
PREDICT_THREADS = 2
INFERENCE_ITEM_STATS = None
INFERENCE_POPULARITY = None



# ============================================================================
# Input and eligibility
# ============================================================================


def with_region_key(frame):
    return frame.with_columns(
        pl.col('region_id').cast(pl.Int64).fill_null(REGION_UNKNOWN).alias('region_key')
    )

def enrich_queries(queries):
    meta = catalog.select(
        pl.col('item_id').alias('anchor_item_id'),
        'microcat_id',
        'region_key',
        pl.col('location_id').alias('anchor_location_id'),
        pl.lit(True).alias('anchor_in_catalog')
    )
    result = queries.lazy().join(meta, on='anchor_item_id', how='left').collect(engine='streaming')
    missing = result.filter(pl.col('anchor_in_catalog').is_null())
    if missing.height:
        raise ValueError(
            f'{missing.height} anchors are missing from the catalog; inspect before proceeding.'
        )
    return result.drop('anchor_in_catalog')

def load_contacts(queries, cutoff, source=None):
    source = history if source is None else source
    users = queries.select('user_id').unique().lazy()
    contacts = (
        source.filter(
            (
                pl.col('event_type') == 'first_text_message'
            ) & (pl.col('event_time_offset_us') < cutoff)
        )
        .select('user_id', 'item_id')
        .join(users, on='user_id', how='semi')
        .group_by('user_id')
        .agg(pl.col('item_id').unique().alias('contacted'))
        .collect(engine='streaming')
    )
    return {u: set(items) for u, items in contacts.iter_rows()}

def allowed_ordered(sources, anchor, contacted, k=None):
    seen = set(contacted)
    seen.add(anchor)
    result = []
    if k is not None and k <= 0:
        return result
    for items in sources:
        for item in items:
            if item is None or item in seen:
                continue
            seen.add(item)
            result.append(item)
            if k is not None and len(result) == k:
                return result
    return result


# ============================================================================
# Candidate generation: popularity and personal history
# ============================================================================


def build_popularity_lists(queries, cutoff, contacts, k=K_DIAGNOSTIC, window_days=7):
    segments = queries.select(SEGMENT).unique().lazy()
    reserve = k + max((len(x) for x in contacts.values()), default=0) + 1
    pop = (
        history.filter(
            (
                pl.col('event_time_offset_us') >= cutoff - window_days * US_PER_DAY
            ) & (pl.col('event_time_offset_us') < cutoff)
        )
        .group_by('item_id')
        .agg(
            (pl.col('event_type') == 'first_text_message').sum().alias('messages'),
            (pl.col('event_type') == 'favorite').sum().alias('favorites'),
            (pl.col('event_type') == 'view').sum().alias('views')
        )
    )
    active = (
        catalog.select('item_id', *SEGMENT)
        .join(segments, on=SEGMENT, how='semi')
        .join(pop, on='item_id', how='left')
        .with_columns(pl.col('messages', 'favorites', 'views').fill_null(0))
    )
    lists = (
        active.sort(
            [*SEGMENT, 'messages', 'favorites', 'views', 'item_id'],
            descending=[False, False, True, True, True, False]
        )
        .group_by(SEGMENT)
        .agg(pl.col('item_id').head(reserve).alias('items'))
        .collect(engine='streaming')
    )
    return {(c, r): items for c, r, items in lists.iter_rows()}

def build_personal_pairs(queries, cutoff):
    keys = queries.select('user_id', *SEGMENT).unique().lazy()
    events = (
        history.filter(
            (
                pl.col('event_time_offset_us') < cutoff
            ) & pl.col('event_type').is_in(['view', 'favorite'])
        )
        .select('user_id', 'item_id', 'event_type', 'event_time_offset_us')
        .join(keys.select('user_id').unique(), on='user_id', how='semi')
    )
    pairs = (
        events.group_by('user_id', 'item_id')
        .agg(
            pl.col('event_time_offset_us').max().alias('last_event'),
            pl.col('event_time_offset_us').filter(
                pl.col('event_type') == 'view'
            ).max().alias('last_view'),
            pl.col('event_time_offset_us').filter(
                pl.col('event_type') == 'favorite'
            ).max().alias('last_favorite'),
            (pl.col('event_type') == 'view').sum().alias('n_views'),
            (pl.col('event_type') == 'favorite').sum().alias('n_favorites')
        )
        .join(catalog.select('item_id', *SEGMENT), on='item_id', how='inner')
        .join(keys, on=['user_id', *SEGMENT], how='semi')
        .collect(engine='streaming')
    )
    return pairs

def personal_lists(pairs, cutoff, window_days, favorite_boost_hours):
    start = cutoff - window_days * US_PER_DAY
    recent_fav = (
        pl.when(pl.col('last_favorite') >= start)
        .then(pl.col('last_favorite') + favorite_boost_hours * US_PER_HOUR)
        .otherwise(None)
    )
    ranked = (
        pairs.filter(pl.col('last_event') >= start)
        .with_columns(pl.max_horizontal('last_event', recent_fav).alias('score'))
        .sort(
            ['user_id', *SEGMENT, 'score', 'n_views', 'item_id'],
            descending=[False, False, False, True, True, False]
        )
        .group_by('user_id', *SEGMENT)
        .agg(pl.col('item_id').alias('items'))
    )
    return {(u, c, r): items for u, c, r, items in ranked.iter_rows()}

def predict_sources(queries, contacts, pop, personal=None, k=K_DIAGNOSTIC, use_fallback=True):
    personal = {} if personal is None else personal
    rows = []
    for qid, u, a, c, r in queries.select(
        'request_id',
        'user_id',
        'anchor_item_id',
        *SEGMENT
    ).iter_rows():
        lists = [personal.get((u, c, r), [])]
        if use_fallback:
            lists.append(pop.get((c, r), []))
        rows.append((qid, allowed_ordered(lists, a, contacts.get(u, set()), k)))
    return pl.DataFrame(
        rows,
        schema={'request_id': queries.schema['request_id'], 'item_ids': pl.List(item_dtype)},
        orient='row'
    )

# Проверяем не только длину списка, но и каталог, сегмент, прошлые контакты и отсутствие anchor.
def validate_predictions(queries, predictions, contacts, k=None):
    assert predictions.height == queries.height
    assert predictions['request_id'].n_unique() == predictions.height
    joined = (
        queries.select('request_id', 'user_id', 'anchor_item_id', *SEGMENT)
        .join(predictions, on='request_id', how='left')
    )
    assert joined['item_ids'].null_count() == 0
    short = 0
    for u, a, items in joined.select('user_id', 'anchor_item_id', 'item_ids').iter_rows():
        assert len(items) == len(set(items)), 'Duplicate recommendation'
        assert a not in items, 'Anchor in recommendations'
        assert not contacts.get(u, set()).intersection(items), 'Previous contact in recommendations'
        if k is not None:
            assert len(items) <= k
            short += len(items) < k
    long = (
        joined.lazy()
        .select('item_ids', *SEGMENT)
        .explode('item_ids')
        .filter(pl.col('item_ids').is_not_null())
        .rename({'item_ids': 'item_id'})
        .unique()
    )
    invalid = (
        long.join(catalog.select('item_id', *SEGMENT), on=['item_id', *SEGMENT], how='anti')
        .limit(10)
        .collect(engine='streaming')
    )
    assert invalid.is_empty(), invalid
    return short


# ============================================================================
# Historical episode retrieval
# ============================================================================


EPISODE_US = 6 * US_PER_HOUR

EPISODE_HISTORY_DAYS = 14

MISSION_SEEDS = 12

MAX_POSTINGS = 1000

MAX_NEIGHBORS = 50

MISSION_BATCH = 64

MISSION_KEYS = ['user_id', *SEGMENT]

EPISODE_KEYS = ['neighbor_user', *SEGMENT, 'episode_end']

# Намерение объединяет все anchor одного пользователя в сегменте; seed не зависят от конкретного request_id.
def make_missions(q, pairs, cutoff):
    missions = q.select(MISSION_KEYS).unique().sort(MISSION_KEYS).with_row_index('mission_id')
    seeds = (
        pairs.filter(pl.col('last_event') >= cutoff - US_PER_DAY)
        .join(missions, on=MISSION_KEYS, how='inner')
        .with_columns(
            (1.0 / (1.0 + (cutoff - pl.col('last_event')) / US_PER_HOUR / 6)).alias('seed_weight')
        )
        .sort(['mission_id', 'seed_weight', 'item_id'], descending=[False, True, False])
        .group_by('mission_id', maintain_order=True)
        .head(MISSION_SEEDS)
        .select('mission_id', *MISSION_KEYS, pl.col('item_id').alias('seed_id'), 'seed_weight')
    )
    return (missions, seeds)

# Частоту seed считаем до усечения postings, иначе редкость популярных объявлений была бы завышена.
def build_episode_postings(seeds, cutoff):
    t = pl.col('event_time_offset_us')
    seed_meta = seeds.select('seed_id', *SEGMENT).unique().lazy().rename({'seed_id': 'item_id'})
    postings = (
        history.filter(
            (
                t >= cutoff - EPISODE_HISTORY_DAYS * US_PER_DAY
            ) & (t < cutoff - TARGET_WINDOW) & pl.col('event_type').is_in(['view', 'favorite'])
        )
        .select('user_id', 'item_id', 'event_time_offset_us')
        .join(seed_meta, on='item_id', how='inner')
        .with_columns(((t // EPISODE_US + 1) * EPISODE_US).alias('episode_end'))
        .filter(pl.col('episode_end') + TARGET_WINDOW <= cutoff)
        .select(
            pl.col('user_id').alias('neighbor_user'),
            pl.col('item_id').alias('seed_id'),
            *SEGMENT,
            'episode_end'
        )
        .unique()
        .collect(engine='streaming')
    )
    freq = postings.group_by('seed_id').len().rename({'len': 'posting_count'})
    postings = (
        postings.sort(['seed_id', 'episode_end', 'neighbor_user'], descending=[False, True, False])
        .group_by('seed_id', maintain_order=True)
        .head(MAX_POSTINGS)
        .join(freq, on='seed_id')
        .with_columns((1.0 / (1.0 + pl.col('posting_count').cast(pl.Float64).log())).alias('idf'))
    )
    return postings

# Ограничение числа соседей действует после подсчёта всех совпадающих seed.
def episode_neighbors(seeds, postings):
    parts = []
    for start in range(0, int(seeds['mission_id'].max() or 0) + 1, MISSION_BATCH):
        sub = seeds.filter(
            pl.col('mission_id').is_between(start, start + MISSION_BATCH, closed='left')
        )
        x = (
            sub.join(postings, on=['seed_id', *SEGMENT], how='inner')
            .filter(pl.col('user_id') != pl.col('neighbor_user'))
            .group_by('mission_id', *EPISODE_KEYS)
            .agg(
                pl.len().alias('overlap'),
                (pl.col('seed_weight') * pl.col('idf')).sum().alias('similarity')
            )
            .sort(
                ['mission_id', 'similarity', 'overlap', 'episode_end', 'neighbor_user'],
                descending=[False, True, True, True, False]
            )
            .group_by('mission_id', maintain_order=True)
            .head(MAX_NEIGHBORS)
        )
        parts.append(x)
    return pl.concat(parts)

def episode_response_table(neighbors, cutoff, source=None, catalog_source=None):
    """Сводим события к отклику конкретного шестичасового эпизода."""
    source = history if source is None else source
    cat = catalog if catalog_source is None else catalog_source
    t = pl.col('event_time_offset_us')
    assert TARGET_WINDOW % EPISODE_US == 0
    episodes = neighbors.select(EPISODE_KEYS).unique()
    # Каждое окно отклика состоит из четырёх непересекающихся бакетов.
    # Вместо соединения всех событий пользователя с каждым его эпизодом
    # связываем событие только с теми окнами, куда оно действительно попало.
    windows = pl.concat(
        [
            episodes.with_columns(
                (pl.col('episode_end') + offset * EPISODE_US).alias('_bucket')
            ) for offset in range(TARGET_WINDOW // EPISODE_US)
        ]
    ).lazy()
    bucket_keys = ['neighbor_user', *SEGMENT, '_bucket']
    users = episodes.select('neighbor_user').unique().rename({'neighbor_user': 'user_id'})
    events = (
        source.filter(
            (
                t >= cutoff - EPISODE_HISTORY_DAYS * US_PER_DAY
            ) & (t < cutoff) & pl.col('event_type').is_in(['view', 'favorite', 'first_text_message'])
        )
        .select('user_id', 'item_id', 'event_type', 'event_time_offset_us')
        .join(users.lazy(), on='user_id', how='semi')
        .join(cat.select('item_id', *SEGMENT), on='item_id', how='inner')
        .rename({'user_id': 'neighbor_user'})
        .with_columns((t // EPISODE_US * EPISODE_US).alias('_bucket'))
        .join(windows.select(bucket_keys).unique(), on=bucket_keys, how='semi')
        .group_by(*bucket_keys, 'item_id')
        .agg(
            (pl.col('event_type') == 'first_text_message').any().cast(pl.Float64).alias('contact'),
            pl.col('event_type').is_in(['view', 'favorite']).any().cast(pl.Float64).alias('interest')
        )
        .join(windows, on=bucket_keys, how='inner')
        .group_by(*EPISODE_KEYS, 'item_id')
        .agg(pl.col('contact', 'interest').max())
        .collect(engine='streaming')
    )
    return events

def vote_batches(neighbors, events, row_budget=300_000, max_missions=64):
    """Ограничиваем объём соединения, а не только число запросов."""
    if neighbors.is_empty() or events.is_empty():
        return
    sizes = events.group_by(EPISODE_KEYS).len().rename({'len': '_event_count'})
    costs = (
        neighbors.join(sizes, on=EPISODE_KEYS, how='left')
        .group_by('mission_id')
        .agg(pl.col('_event_count').fill_null(0).cast(pl.Int64).sum().alias('cost'))
        .sort('mission_id')
    )
    ids = []
    cost = 0
    for mission_id, rows in costs.iter_rows():
        if ids and (cost + rows > row_budget or len(ids) >= max_missions):
            yield neighbors.filter(pl.col('mission_id').is_in(ids))
            ids, cost = ([], 0)
        ids.append(mission_id)
        cost += rows
    if ids:
        yield neighbors.filter(pl.col('mission_id').is_in(ids))

def episode_votes(neighbors, cutoff, source=None, catalog_source=None):
    vote_columns = ['contact_vote', 'view_vote', 'multi_contact_vote', 'multi_view_vote']
    empty = pl.DataFrame(
        schema={
            'mission_id': neighbors.schema['mission_id'],
            'item_id': (
                catalog if catalog_source is None else catalog_source
            ).collect_schema()['item_id'],
            **{name: pl.Float64 for name in vote_columns}
        }
    )
    if neighbors.is_empty():
        return empty
    events = episode_response_table(neighbors, cutoff, source, catalog_source)
    parts = []
    for sub in vote_batches(neighbors, events):
        # Один сосед голосует за объявление максимум один раз.
        votes = (
            sub.join(events, on=EPISODE_KEYS, how='inner')
            .group_by('mission_id', 'neighbor_user', 'item_id')
            .agg(
                (pl.col('similarity') * pl.col('contact')).max().alias('contact_vote'),
                (pl.col('similarity') * pl.col('interest')).max().alias('view_vote'),
                (
                    pl.col('similarity') * pl.col('contact') * (pl.col('overlap') >= 2)
                ).max().alias('multi_contact_vote'),
                (
                    pl.col('similarity') * pl.col('interest') * (pl.col('overlap') >= 2)
                ).max().alias('multi_view_vote')
            )
            .group_by('mission_id', 'item_id')
            .agg(pl.col(vote_columns).sum())
        )
        parts.append(votes)
    return pl.concat(parts) if parts else empty

def vote_lists(votes, score, k=1000):
    x = (
        votes.filter(pl.col(score) > 0)
        .sort(['mission_id', score, 'item_id'], descending=[False, True, False])
        .group_by('mission_id', maintain_order=True)
        .agg(pl.col('item_id').head(k).alias('items'))
    )
    return dict(x.iter_rows())


# ============================================================================
# Features for known listings
# ============================================================================


SEEN_WINDOWS_MIN = (10, 30, 60, 180, 360, 720, 1440, 4320, 10080)

SEEN_GROUP = ['user_id', *SEGMENT]

SEEN_KEY = ['user_id', 'item_id']

SEEN_FEATURES = [
    'age_interest_h',
    'age_view_h',
    'age_favorite_h',
    'age_first_h',
    'interest_span_h',
    'views_total',
    'favorites_total',
    'active_hours',
    'active_days',
    'views_after_favorite',
    *[f'views_{m}m' for m in SEEN_WINDOWS_MIN],
    *[f'favorites_{m}m' for m in (60, 360, 1440, 10080)],
    'segment_interests',
    'segment_views_6h',
    'segment_views_24h',
    'segment_favorites',
    'segment_previous_contacts',
    'interest_rank',
    'view_rank',
    'favorite_rank',
    'view_share_24h',
    'recent_rank_fraction',
    'is_latest',
    *[f'item_{s}_{d}d' for d in (1, 7) for s in ('views', 'favorites', 'contacts', 'users')],
    'item_contact_view_proxy',
    'item_view_trend'
]

# Агрегаты пользователя сначала включают контактированные альтернативы как контекст, затем исключаем их из кандидатов.
def seen_features(q, cutoff, source=None, catalog_source=None):
    source = history if source is None else source
    cat = catalog if catalog_source is None else catalog_source
    keys = q.select(SEEN_GROUP).unique().lazy()
    t = pl.col('event_time_offset_us')
    v = pl.col('event_type') == 'view'
    f = pl.col('event_type') == 'favorite'
    m = pl.col('event_type') == 'first_text_message'
    interest = v | f
    events = (
        source.filter(t < cutoff)
        .select('user_id', 'item_id', 'event_type', 'event_time_offset_us')
        .join(keys.select('user_id').unique(), on='user_id', how='semi')
        .join(cat.select('item_id', *SEGMENT), on='item_id', how='inner')
        .join(keys, on=SEEN_GROUP, how='semi')
    )
    events = events.with_columns(t.filter(f).max().over(SEEN_KEY).alias('_last_fav'))
    pairs = events.group_by(*SEEN_KEY, *SEGMENT).agg(
        t.filter(interest).max().alias('_last'),
        t.filter(v).max().alias('_view'),
        t.filter(f).max().alias('_fav'),
        t.filter(interest).min().alias('_first'),
        v.sum().alias('views_total'),
        f.sum().alias('favorites_total'),
        m.sum().alias('_contacts'),
        (t.filter(interest) // US_PER_HOUR).n_unique().alias('active_hours'),
        (t.filter(interest) // US_PER_DAY).n_unique().alias('active_days'),
        (v & (t > pl.col('_last_fav'))).fill_null(False).sum().alias('views_after_favorite'),
        *[
            (
                v & (t >= cutoff - minutes * 60_000_000)
            ).sum().alias(f'views_{minutes}m') for minutes in SEEN_WINDOWS_MIN
        ],
        *[
            (
                f & (t >= cutoff - minutes * 60_000_000)
            ).sum().alias(f'favorites_{minutes}m') for minutes in (60, 360, 1440, 10080)
        ]
    ).collect(engine='streaming')
    # Context counts include earlier contacted alternatives; they are not candidates.
    context = (
        pairs.group_by(SEEN_GROUP)
        .agg(
            pl.col('_last').is_not_null().sum().alias('segment_interests'),
            pl.col('views_360m').sum().alias('segment_views_6h'),
            pl.col('views_1440m').sum().alias('segment_views_24h'),
            pl.col('favorites_total').sum().alias('segment_favorites'),
            (pl.col('_contacts') > 0).sum().alias('segment_previous_contacts')
        )
    )
    pairs = (
        pairs.filter(pl.col('_last').is_not_null() & (pl.col('_contacts') == 0))
        .join(context, on=SEEN_GROUP, how='left')
        .with_columns(
            ((cutoff - pl.col('_last')) / US_PER_HOUR).alias('age_interest_h'),
            ((cutoff - pl.col('_view')) / US_PER_HOUR).alias('age_view_h'),
            ((cutoff - pl.col('_fav')) / US_PER_HOUR).alias('age_favorite_h'),
            ((cutoff - pl.col('_first')) / US_PER_HOUR).alias('age_first_h'),
            ((pl.col('_last') - pl.col('_first')) / US_PER_HOUR).alias('interest_span_h'),
            pl.col('_last').rank(
                method='min',
                descending=True
            ).over(SEEN_GROUP).alias('interest_rank'),
            pl.col('_view').rank(method='min', descending=True).over(SEEN_GROUP).alias('view_rank'),
            pl.col('_fav').rank(
                method='min',
                descending=True
            ).over(SEEN_GROUP).alias('favorite_rank')
        )
        .with_columns(
            (pl.col('views_1440m') / (1 + pl.col('segment_views_24h'))).alias('view_share_24h'),
            (pl.col('interest_rank') / pl.len().over(SEEN_GROUP)).alias('recent_rank_fraction'),
            (pl.col('interest_rank') == 1).alias('is_latest')
        )
    )
    item_keys = pairs.select('item_id').unique().lazy()
    if INFERENCE_ITEM_STATS is not None and source is history and (cutoff == TEST_CUTOFF):
        global_counts = INFERENCE_ITEM_STATS.select(
            'item_id',
            *[f'item_{s}_{d}d' for d in (1, 7) for s in ('views', 'favorites', 'contacts', 'users')]
        ).join(item_keys, on='item_id', how='semi').collect(engine='streaming')
    else:
        global_counts = (
            source.filter((t >= cutoff - 7 * US_PER_DAY) & (t < cutoff))
            .select('user_id', 'item_id', 'event_type', 'event_time_offset_us')
            .join(item_keys, on='item_id', how='semi')
            .group_by('item_id').agg(
            *[
                (
                    expr & (t >= cutoff - d * US_PER_DAY)
                ).sum().alias(f'item_{s}_{d}d') for d in (1, 7) for s,
                expr in [('views', v), ('favorites', f), ('contacts', m)]
            ],
            *[
                pl.col('user_id').filter(
                    t >= cutoff - d * US_PER_DAY
                ).n_unique().alias(f'item_users_{d}d') for d in (1, 7)
            ]
        ).collect(engine='streaming')
        )
    pairs = (
        pairs.join(global_counts, on='item_id', how='left')
        .with_columns(pl.col([
            f'item_{s}_{d}d' for d in (1, 7)
            for s in ('views', 'favorites', 'contacts', 'users')
        ]).fill_null(0))
        .with_columns(
        (
            (pl.col('item_contacts_7d') + 1) / (pl.col('item_views_7d') + 50)
        ).alias('item_contact_view_proxy'),
        ((pl.col('item_views_1d') + 1) / (pl.col('item_views_7d') + 7)).alias('item_view_trend')
    ).select(*SEEN_KEY, *SEGMENT, *SEEN_FEATURES).with_columns(pl.col(SEEN_FEATURES).cast(pl.Float32))
    )
    assert pairs.select(SEEN_KEY).unique().height == pairs.height
    return pairs


# ============================================================================
# Fresh episode retrieval
# ============================================================================


FRESH_DAYS = 7

FRESH_HALF_LIFE_H = 72

FRESH_RRF_C = 20

FRESH_SCORE_COLS = [
    'fresh_view_vote',
    'fresh_contact_vote',
    'fresh_favorite_vote',
    'fresh_users',
    'fresh_vote'
]

def fresh_postings(seeds, cutoff, source=None):
    source = history if source is None else source
    t = pl.col('event_time_offset_us')
    assert cutoff % EPISODE_US == 0, 'Use an aligned cutoff for complete co-interest buckets.'
    meta = seeds.select('seed_id', *SEGMENT).unique().lazy().rename({'seed_id': 'item_id'})
    x = (
        source.filter(
            (
                t >= cutoff - FRESH_DAYS * US_PER_DAY
            ) & (t < cutoff) & pl.col('event_type').is_in(['view', 'favorite'])
        )
        .select('user_id', 'item_id', 'event_time_offset_us')
        .join(meta, on='item_id', how='inner')
        .with_columns(((t // EPISODE_US + 1) * EPISODE_US).alias('episode_end'))
        .filter(pl.col('episode_end') <= cutoff)
        .select(
            pl.col('user_id').alias('neighbor_user'),
            pl.col('item_id').alias('seed_id'),
            *SEGMENT,
            'episode_end'
        )
        .unique()
        .collect(engine='streaming')
    )
    freq = x.group_by('seed_id').len().rename({'len': 'posting_count'})
    return (
        x.sort(['seed_id', 'episode_end', 'neighbor_user'], descending=[False, True, False])
        .group_by('seed_id', maintain_order=True)
        .head(MAX_POSTINGS)
        .join(freq, on='seed_id')
        .with_columns((1 / (1 + pl.col('posting_count').cast(pl.Float64).log())).alias('idf'))
    )

def fresh_episode_votes(neighbors, cutoff, source=None, catalog_source=None):
    source = history if source is None else source
    cat = catalog if catalog_source is None else catalog_source
    t = pl.col('event_time_offset_us')
    empty_schema = {
        'mission_id': neighbors.schema['mission_id'],
        'item_id': cat.collect_schema()['item_id'],
        **{c: pl.Float64 for c in FRESH_SCORE_COLS}
    }
    if neighbors.is_empty():
        return pl.DataFrame(schema=empty_schema)
    users = neighbors.select('neighbor_user').unique().rename({'neighbor_user': 'user_id'}).lazy()
    ep = neighbors.select(EPISODE_KEYS).unique().lazy()
    events = (
        source.filter(
            (t >= cutoff - FRESH_DAYS * US_PER_DAY) & (t < cutoff) & pl.col('event_type').is_in(
                ['view', 'favorite', 'first_text_message']
            )
        )
        .select('user_id', 'item_id', 'event_type', 'event_time_offset_us')
        .join(users, on='user_id', how='semi')
        .join(cat.select('item_id', *SEGMENT), on='item_id', how='inner')
        .rename({'user_id': 'neighbor_user'})
        .with_columns(((t // EPISODE_US + 1) * EPISODE_US).alias('episode_end'))
        .join(ep, on=EPISODE_KEYS, how='semi')
        .group_by(*EPISODE_KEYS, 'item_id')
        .agg(
            (pl.col('event_type') == 'view').any().cast(pl.Float64).alias('_view'),
            (pl.col('event_type') == 'favorite').any().cast(pl.Float64).alias('_favorite'),
            (pl.col('event_type') == 'first_text_message').any().cast(pl.Float64).alias('_contact')
        )
        .with_columns(pl.len().over(EPISODE_KEYS).alias('_episode_size'))
        .collect(engine='streaming')
    )
    assert neighbors['episode_end'].max() <= cutoff
    parts = []
    for sub in vote_batches(neighbors, events):
        x = (
            sub.join(events, on=EPISODE_KEYS, how='inner')
            .with_columns(
                (
                    pl.col('similarity') * pl.lit(2.0).pow(
                        -(cutoff - pl.col('episode_end')) / US_PER_HOUR / FRESH_HALF_LIFE_H
                    ) / pl.col('_episode_size').cast(pl.Float64).sqrt()
                ).alias('_weight')
            )
            .group_by('mission_id', 'neighbor_user', 'item_id')
            .agg(
                (pl.col('_weight') * pl.col('_view')).max().alias('fresh_view_vote'),
                (pl.col('_weight') * pl.col('_contact')).max().alias('fresh_contact_vote'),
                (pl.col('_weight') * pl.col('_favorite')).max().alias('fresh_favorite_vote')
            )
            .group_by('mission_id', 'item_id')
            .agg(
                pl.col('fresh_view_vote', 'fresh_contact_vote', 'fresh_favorite_vote').sum(),
                pl.len().cast(pl.Float64).alias('fresh_users')
            )
            .with_columns(
                (
                    pl.col('fresh_view_vote') + 2 * pl.col('fresh_favorite_vote') + 3 * pl.col('fresh_contact_vote')
                ).alias('fresh_vote')
            )
        )
        parts.append(x)
    return pl.concat(parts) if parts else pl.DataFrame(schema=empty_schema)

# Объединяем ранги, а не абсолютные голоса: шкалы исторического и свежего индекса различаются.
def fuse_discovery_votes(old, fresh, c=FRESH_RRF_C):
    parts = []
    for frame, score in [(old, 'mixed_vote'), (fresh, 'fresh_vote')]:
        ranks = (
            frame.filter(pl.col(score) > 0)
            .select('mission_id', 'item_id', score)
            .sort(['mission_id', score, 'item_id'], descending=[False, True, False])
            .with_columns(pl.col('item_id').cum_count().over('mission_id').alias('_rank'))
            .select('mission_id', 'item_id', (1 / (c + pl.col('_rank'))).alias('hybrid_vote'))
        )
        parts.append(ranks)
    return pl.concat(parts).group_by('mission_id', 'item_id').agg(pl.col('hybrid_vote').sum())


# ============================================================================
# Features for new listings
# ============================================================================


DISC_GRAPH_K = 200

DISC_POP_K = 100

DISC_VOTES = [
    'contact_vote',
    'view_vote',
    'multi_contact_vote',
    'multi_view_vote',
    'mixed_vote',
    *FRESH_SCORE_COLS,
    'hybrid_vote'
]

DISC_SOURCE_SCORES = ['mixed_vote', 'fresh_vote', 'hybrid_vote']

DISC_HOURS = (1, 6, 24, 168)

DISC_COUNTS = [
    f'disc_{kind}_{h}h' for h in DISC_HOURS for kind in ('views', 'favorites', 'contacts', 'users')
]

DISC_FEATURES = [
    *DISC_VOTES,
    *[f'rank_{s}' for s in DISC_SOURCE_SCORES],
    'pop_rank',
    'source_count',
    'n_seen',
    'n_candidates',
    'same_latest_location',
    'location_interest_share',
    *DISC_COUNTS,
    'first_observed_age_h',
    'last_observed_age_h',
    'view_trend',
    'contact_view_proxy',
    'favorite_view_proxy'
]

# Ограничиваем каждый источник после исключения личной истории и контактов, иначе часть бюджета теряется.
def discovery_pool(
    missions,
    pairs,
    contacts,
    pop,
    old,
    fresh,
    hybrid,
    graph_k=DISC_GRAPH_K,
    pop_k=DISC_POP_K
):
    seen = defaultdict(set)
    for u, c, r, i in pairs.select(*MISSION_KEYS, 'item_id').iter_rows():
        seen[u, c, r].add(i)
    sources = [
        vote_lists(old, 'mixed_vote', k=2000),
        vote_lists(fresh, 'fresh_vote', k=2000),
        vote_lists(hybrid, 'hybrid_vote', k=2000)
    ]
    rows = []
    for mid, u, c, r in missions.select('mission_id', *MISSION_KEYS).iter_rows():
        forbidden = seen.get((u, c, r), set()) | contacts.get(u, set())
        # Anchor belongs to the available personal history and is excluded here as well.
        rankings = [
            {
                i: j for j,
                i in enumerate(
                    islice((i for i in source.get(mid, []) if i not in forbidden), graph_k),
                    1
                )
            } for source in sources
        ]
        pr = {
            i: j for j,
            i in enumerate(islice((i for i in pop.get((c, r), []) if i not in forbidden), pop_k), 1)
        }
        union = set(pr).union(*(set(x) for x in rankings))
        for i in sorted(union):
            rows.append(
                (
                    mid,
                    i,
                    *[rank.get(i, 0) for rank in rankings],
                    pr.get(i, 0),
                    sum((i in rank for rank in rankings))
                )
            )
    schema = {
        'mission_id': missions.schema['mission_id'],
        'item_id': item_dtype,
        **{f'rank_{s}': pl.UInt16 for s in DISC_SOURCE_SCORES},
        'pop_rank': pl.UInt16,
        'source_count': pl.UInt8
    }
    result = pl.DataFrame(rows, schema=schema, orient='row')
    assert result.select('mission_id', 'item_id').unique().height == result.height
    return result

# Глобальные признаки используют только события до cutoff; нули и пропуски имеют разный смысл.
def discovery_features(
    missions,
    pairs,
    contacts,
    pop,
    old,
    fresh,
    hybrid,
    cutoff,
    source=None,
    catalog_source=None
):
    source = history if source is None else source
    cat = catalog if catalog_source is None else catalog_source
    t = pl.col('event_time_offset_us')
    v = pl.col('event_type') == 'view'
    f = pl.col('event_type') == 'favorite'
    m = pl.col('event_type') == 'first_text_message'
    x = discovery_pool(missions, pairs, contacts, pop, old, fresh, hybrid)
    x = (
        x.join(
            old.select(
                'mission_id',
                'item_id',
                'contact_vote',
                'view_vote',
                'multi_contact_vote',
                'multi_view_vote',
                'mixed_vote'
            ),
            on=['mission_id', 'item_id'],
            how='left'
        )
        .join(
            fresh.select('mission_id', 'item_id', *FRESH_SCORE_COLS),
            on=['mission_id', 'item_id'],
            how='left'
        )
        .join(
            hybrid.select('mission_id', 'item_id', 'hybrid_vote'),
            on=['mission_id', 'item_id'],
            how='left'
        )
        .with_columns(pl.col(DISC_VOTES).fill_null(0))
        .join(missions, on='mission_id', how='left')
        .with_columns(pl.len().over('mission_id').alias('n_candidates'))
    )
    key_items = x.select('item_id').unique().lazy()
    if INFERENCE_ITEM_STATS is not None and source is history and (cutoff == TEST_CUTOFF):
        global_counts = (
            INFERENCE_ITEM_STATS.select('item_id', *['_first', '_last', *DISC_COUNTS])
            .join(key_items, on='item_id', how='semi')
            .collect(engine='streaming')
        )
    else:
        global_counts = (
            source.filter(t < cutoff)
            .select('user_id', 'item_id', 'event_type', 'event_time_offset_us')
            .join(key_items, on='item_id', how='semi')
            .group_by('item_id').agg(
            t.min().alias('_first'),
            t.max().alias('_last'),
            *[
                (
                    expr & (t >= cutoff - h * US_PER_HOUR)
                ).sum().alias(f'disc_{kind}_{h}h') for h in DISC_HOURS for kind,
                expr in [('views', v), ('favorites', f), ('contacts', m)]
            ],
            *[
                pl.col('user_id').filter(
                    t >= cutoff - h * US_PER_HOUR
                ).n_unique().alias(f'disc_users_{h}h') for h in DISC_HOURS
            ]
        ).collect(engine='streaming')
        )
    all_items = pl.concat([x.select('item_id'), pairs.select('item_id')]).unique().lazy()
    meta = (
        cat.select('item_id', 'location_id')
        .join(all_items, on='item_id', how='semi')
        .collect(engine='streaming')
    )
    interests = (
        pairs.join(missions, on=MISSION_KEYS, how='inner')
        .join(meta, on='item_id', how='left')
    )
    latest = (
        interests.sort(['mission_id', 'last_event', 'item_id'], descending=[False, True, False])
        .group_by('mission_id')
        .agg(pl.col('location_id').first().alias('_latest_location'), pl.len().alias('n_seen'))
    )
    geo = interests.group_by('mission_id', 'location_id').len().rename({'len': '_location_count'})
    x = (
        x.join(global_counts, on='item_id', how='left')
        .join(meta, on='item_id', how='left')
        .join(latest, on='mission_id', how='left')
        .join(geo, on=['mission_id', 'location_id'], how='left')
        .with_columns(
            pl.col(DISC_COUNTS).fill_null(0),
            pl.col('n_seen').fill_null(0),
            ((cutoff - pl.col('_first')) / US_PER_HOUR).alias('first_observed_age_h'),
            ((cutoff - pl.col('_last')) / US_PER_HOUR).alias('last_observed_age_h'),
            (
                pl.col('location_id') == pl.col('_latest_location')
            ).fill_null(False).alias('same_latest_location')
        )
        .with_columns(
            (
                pl.col('_location_count').fill_null(0) / (1 + pl.col('n_seen'))
            ).alias('location_interest_share'),
            ((pl.col('disc_views_6h') + 1) / (pl.col('disc_views_168h') + 28)).alias('view_trend'),
            (
                (pl.col('disc_contacts_168h') + 1) / (pl.col('disc_views_168h') + 50)
            ).alias('contact_view_proxy'),
            (
                (pl.col('disc_favorites_168h') + 1) / (pl.col('disc_views_168h') + 50)
            ).alias('favorite_view_proxy')
        )
    )
    assert x.height == x.select('mission_id', 'item_id').unique().height
    return (
        x.select('mission_id', 'user_id', 'item_id', *SEGMENT, *DISC_FEATURES)
        .with_columns(pl.col(DISC_FEATURES).cast(pl.Float32))
    )

def build_discovery_sources(q, pairs, cutoff):
    missions, seeds = make_missions(q, pairs, cutoff)
    posts = build_episode_postings(seeds, cutoff)
    neighbors = episode_neighbors(seeds, posts)
    old = episode_votes(neighbors, cutoff).with_columns(
        (pl.col('view_vote') + 3 * pl.col('contact_vote')).alias('mixed_vote')
    )
    del posts, neighbors
    gc.collect()
    posts = fresh_postings(seeds, cutoff)
    neighbors = episode_neighbors(seeds, posts)
    fresh = fresh_episode_votes(neighbors, cutoff)
    del posts, neighbors, seeds
    gc.collect()
    return (missions, old, fresh, fuse_discovery_votes(old, fresh))

def discovery_lists(x, scores):
    result = (
        x.select('mission_id', 'item_id')
        .with_columns(pl.Series('_score', np.asarray(scores, dtype=np.float64)))
        .sort(['mission_id', '_score', 'item_id'], descending=[False, True, False])
        .group_by('mission_id', maintain_order=True)
        .agg(pl.col('item_id').alias('items'))
    )
    return dict(result.iter_rows())

def discovery_rrf(a, b, c=20):
    out = {}
    for mid in a.keys() | b.keys():
        scores = defaultdict(float)
        for seq in (a.get(mid, []), b.get(mid, [])):
            for k, i in enumerate(seq, 1):
                scores[i] += 1 / (c + k)
        out[mid] = sorted(scores, key=lambda i: (-scores[i], i))
    return out


# ============================================================================
# Joint ranking and score fusion
# ============================================================================


JOINT_SEEN_RAW = [
    'age_interest_h',
    'age_favorite_h',
    'interest_span_h',
    'view_share_24h',
    'views_60m',
    'views_1440m',
    'favorites_total',
    'segment_previous_contacts',
    'item_contact_view_proxy',
    'item_view_trend'
]

JOINT_NOVEL_RAW = [
    'hybrid_vote',
    'fresh_view_vote',
    'fresh_contact_vote',
    'disc_users_24h',
    'view_trend',
    'first_observed_age_h',
    'last_observed_age_h',
    'location_interest_share',
    'favorite_view_proxy',
    'contact_view_proxy'
]

JOINT_FEATURES = [
    'is_seen',
    'seen_score',
    'view_score',
    'contact_score',
    'branch_rank',
    'branch_fraction',
    'n_seen_available',
    'n_novel_available',
    'best_seen_score',
    'best_view_score',
    'best_contact_score',
    'seen_score_gap',
    'view_score_gap',
    'contact_score_gap',
    *JOINT_SEEN_RAW,
    *JOINT_NOVEL_RAW
]

def predict_scores(model, matrix, trees):
    if len(matrix) == 0:
        return np.empty(0, dtype=np.float64)
    return model.predict(matrix, num_iteration=trees, num_threads=PREDICT_THREADS)

# Скоры двух веток несопоставимы напрямую; относительные ранги и пропуски дают метамодели дополнительный контекст.
def joint_features(missions, s, d, models, training=False):
    sm, vm, cm = models
    s = s.join(missions, on=MISSION_KEYS, how='inner')
    sx = s.select(SEEN_FEATURES).to_pandas()
    dx = d.select(DISC_FEATURES).to_pandas()
    key = ['mission_id', 'item_id']

    def null_col(name):
        return pl.lit(None, dtype=pl.Float32).alias(name)
    s = s.select(*key, *JOINT_SEEN_RAW, *(['label'] if training else [])).with_columns(
        pl.Series('seen_score', predict_scores(sm, sx, 40), dtype=pl.Float32),
        pl.lit(1, dtype=pl.Float32).alias('is_seen'),
        null_col('view_score'),
        null_col('contact_score'),
        *[null_col(c) for c in JOINT_NOVEL_RAW]
    )
    d = d.select(*key, *JOINT_NOVEL_RAW, *([pl.col('y_contact').alias('label')] if training else [])).with_columns(
        pl.Series('view_score', predict_scores(vm, dx, 100), dtype=pl.Float32),
        pl.Series('contact_score', predict_scores(cm, dx, 100), dtype=pl.Float32),
        pl.lit(0, dtype=pl.Float32).alias('is_seen'),
        null_col('seen_score'),
        *[null_col(c) for c in JOINT_SEEN_RAW]
    )
    del sx, dx
    # Within-branch ranks: known candidates by contact score, new by RRF of view/contact ranks.
    s = s.with_columns(
        pl.col('seen_score').rank(
            method='min',
            descending=True
        ).over('mission_id').alias('branch_rank')
    )
    d = (
        d.with_columns(
            pl.col('view_score').rank(
                method='min',
                descending=True
            ).over('mission_id').alias('_vr'),
            pl.col('contact_score').rank(
                method='min',
                descending=True
            ).over('mission_id').alias('_cr')
        )
        .with_columns((1 / (20 + pl.col('_vr')) + 1 / (20 + pl.col('_cr'))).alias('_rrf'))
        .with_columns(
            pl.col('_rrf').rank(
                method='min',
                descending=True
            ).over('mission_id').alias('branch_rank')
        )
        .drop('_vr', '_cr', '_rrf')
    )
    cols = [
        *key,
        'is_seen',
        'seen_score',
        'view_score',
        'contact_score',
        'branch_rank',
        *JOINT_SEEN_RAW,
        *JOINT_NOVEL_RAW
    ]
    if training:
        cols.append('label')
    x = pl.concat([s.select(cols), d.select(cols)], how='vertical_relaxed')
    assert x.height == x.select(key).unique().height, 'Overlap between candidate branches'
    x = x.with_columns(
        (pl.col('branch_rank') / pl.len().over(['mission_id', 'is_seen'])).alias('branch_fraction'),
        pl.col('is_seen').sum().over('mission_id').alias('n_seen_available'),
        (1 - pl.col('is_seen')).sum().over('mission_id').alias('n_novel_available'),
        *[
            pl.col(f'{b}_score').max().over('mission_id').alias(f'best_{b}_score') for b in (
                'seen',
                'view',
                'contact'
            )
        ]
    ).with_columns(*[(pl.col(f'best_{b}_score') - pl.col(f'{b}_score')).alias(f'{b}_score_gap') for b in ('seen', 'view', 'contact')])
    return x.select(
        *key,
        *JOINT_FEATURES,
        *(['label'] if training else [])
    ).with_columns(pl.col(JOINT_FEATURES).cast(pl.Float32))

def joint_predictions(q, missions, rankings, contacts, pop, k=500):
    rows = []
    for qid, u, a, c, r, mid in q.join(missions, on=MISSION_KEYS, how='left').select(
        'request_id',
        'user_id',
        'anchor_item_id',
        *SEGMENT,
        'mission_id'
    ).iter_rows():
        rows.append(
            (
                qid,
                allowed_ordered(
                    [rankings.get(mid, []), pop.get((c, r), [])],
                    a,
                    contacts.get(u, set()),
                    k
                )
            )
        )
    return pl.DataFrame(
        rows,
        schema={'request_id': q.schema['request_id'], 'item_ids': pl.List(item_dtype)},
        orient='row'
    )


# ============================================================================
# Direct ranking
# ============================================================================


SCALE_FEATURES = [
    'is_seen',
    'n_seen_available',
    'n_novel_available',
    *[f'seen_{c}' for c in SEEN_FEATURES],
    *[f'novel_{c}' for c in DISC_FEATURES]
]

# Пропуски признаков другой ветки оставляем null, а не подменяем нулями.
def direct_joint_features(missions, s, d, training=False):
    keys = ['mission_id', 'item_id']

    def null_col(name):
        return pl.lit(None, dtype=pl.Float32).alias(name)
    s = s.join(missions, on=MISSION_KEYS, how='inner').select(
        *keys,
        pl.lit(1, dtype=pl.Float32).alias('is_seen'),
        *[pl.col(c).cast(pl.Float32).alias(f'seen_{c}') for c in SEEN_FEATURES],
        *[null_col(f'novel_{c}') for c in DISC_FEATURES],
        *([pl.col('label').cast(pl.UInt8)] if training else [])
    )
    d = d.select(
        *keys,
        pl.lit(0, dtype=pl.Float32).alias('is_seen'),
        *[null_col(f'seen_{c}') for c in SEEN_FEATURES],
        *[pl.col(c).cast(pl.Float32).alias(f'novel_{c}') for c in DISC_FEATURES],
        *([pl.col('y_contact').cast(pl.UInt8).alias('label')] if training else [])
    )
    x = pl.concat([s, d], how='vertical_relaxed')
    assert x.select(keys).unique().height == x.height
    x = x.with_columns(
        pl.col('is_seen').sum().over('mission_id').alias('n_seen_available'),
        (1 - pl.col('is_seen')).sum().over('mission_id').alias('n_novel_available')
    )
    return x.select(
        *keys,
        *SCALE_FEATURES,
        *(['label'] if training else [])
    ).with_columns(pl.col(SCALE_FEATURES).cast(pl.Float32))


# ============================================================================
# Frozen prediction pipeline
# ============================================================================


def frozen_intent_predict(q, cutoff, contacts=None, k=500, include_controls=True):
    """Один pipeline для временной оценки и тестового инференса."""
    if contacts is None:
        contacts = load_contacts(q, cutoff)
    assert q.height and q['request_id'].n_unique() == q.height
    started = perf_counter()
    pairs = build_personal_pairs(q, cutoff)
    if INFERENCE_POPULARITY is not None and cutoff == TEST_CUTOFF:
        reserve = 501 + max((len(items) for items in contacts.values()), default=0)
        pop = {
            key: INFERENCE_POPULARITY.get(key, [])[:reserve]
            for key in q.select(SEGMENT).unique().iter_rows()
        }
    else:
        pop = build_popularity_lists(q, cutoff, contacts, k=500)
    missions, old, fresh, hybrid = build_discovery_sources(q, pairs, cutoff)
    d = discovery_features(missions, pairs, contacts, pop, old, fresh, hybrid, cutoff)
    del old, fresh, hybrid
    s = seen_features(q, cutoff)
    # Не держим матрицы двух ranker одновременно: это особенно важно
    # для Direct, где каждый кандидат имеет 88 float32-признаков.
    x = joint_features(
        missions,
        s,
        d,
        (seen_models['lambdarank'], disc_models['y_view'], disc_models['y_contact'])
    )
    ranked_pairs = x.height
    keys = x.select('mission_id', 'item_id')
    joint = discovery_lists(
        x,
        predict_scores(joint_models['joint_ltr'], x.select(JOINT_FEATURES).to_pandas(), 60)
    )
    del x
    raw = direct_joint_features(missions, s, d)
    del s, d
    assert raw.height == ranked_pairs
    assert raw.select('mission_id', 'item_id').join(
        keys,
        on=['mission_id', 'item_id'],
        how='anti'
    ).is_empty()
    del keys
    matrix = raw.select(SCALE_FEATURES).to_numpy().astype(np.float32, copy=False)
    direct = discovery_lists(raw, predict_scores(scale_booster, matrix, 100))
    del raw, matrix
    result = {
        'rrf_direct_100': joint_predictions(
            q,
            missions,
            discovery_rrf(joint, direct, c=20),
            contacts,
            pop,
            k=k
        )
    }
    if include_controls:
        result['joint_ltr_60'] = joint_predictions(q, missions, joint, contacts, pop, k=k)
        result['personal_baseline'] = predict_sources(
            q,
            contacts,
            pop,
            personal_lists(pairs, cutoff, 28, 168),
            k=k
        )
    for pred in result.values():
        validate_predictions(q, pred, contacts, k=k)
    stats = {
        'requests': q.height,
        'missions': missions.height,
        'ranked_pairs': ranked_pairs,
        'seconds': perf_counter() - started
    }
    del pairs, pop, missions, joint, direct
    gc.collect()
    return (result, stats)


# ============================================================================
# Data partitioning and checkpoint utilities
# ============================================================================


def hash_file(path, digest=None):
    digest = hashlib.sha256() if digest is None else digest
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest

def model_fingerprint():
    digest = hashlib.sha256(json.dumps(FROZEN_CONFIG, sort_keys=True).encode())
    for name in sorted(MODEL_FILES):
        digest.update(name.encode())
        hash_file(FROZEN_DIR / name, digest)
    return digest.hexdigest()

def make_shard_map(q, n_shards=N_SHARDS):
    # Балансируем по числу уникальных намерений, не разрезая сегменты.
    work = (
        q.select(MISSION_KEYS).unique()
        .group_by(SEGMENT).len()
        .sort(['len', *SEGMENT], descending=[True, False, False])
    )
    loads = [0] * n_shards
    assignments = []
    for microcat, region, count in work.iter_rows():
        shard = min(range(n_shards), key=lambda i: (loads[i], i))
        assignments.append((microcat, region, shard))
        loads[shard] += count
    mapping = pl.DataFrame(
        assignments,
        schema={**{c: q.schema[c] for c in SEGMENT}, 'shard_id': pl.UInt8},
        orient='row',
    )
    return mapping, loads

def flush_partition(shard, writers, buffers, directory):
    if not buffers[shard]:
        return
    table = pl.concat(buffers[shard]).to_arrow()
    if shard not in writers:
        writers[shard] = pq.ParquetWriter(
            directory / f'{shard:02d}.parquet', table.schema, compression='zstd'
        )
    writers[shard].write_table(table, row_group_size=100_000)
    buffers[shard].clear()

def write_partition(frame, writers, buffers, counts, directory):
    # Собираем небольшие порции до ~100 тыс. строк. Иначе после
    # разбиения получатся сотни мелких row group, замедляющих чтение.
    for key, part in frame.partition_by('shard_id', as_dict=True, maintain_order=False).items():
        shard = int(key[0] if isinstance(key, tuple) else key)
        buffers[shard].append(part.drop('shard_id'))
        counts[shard] += part.height
        if counts[shard] >= 100_000:
            flush_partition(shard, writers, buffers, directory)
            counts[shard] = 0

def close_partitions(writers, buffers, directory):
    try:
        for shard in buffers:
            flush_partition(shard, writers, buffers, directory)
    finally:
        for writer in writers.values():
            writer.close()

def prepare_partitions(mapping, directory):
    """Однопроходное разбиение каталога и истории без загрузки всего лога в RAM."""
    manifest_path = directory / 'manifest.json'
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if all((directory / kind / f'{int(sid):02d}.parquet').is_file()
               for sid in manifest['history_rows'] for kind in ('catalog', 'history')):
            print('Локальные shard уже готовы.')
            return manifest
    temp = directory.with_name(directory.name + '.tmp')
    if temp.exists():
        shutil.rmtree(temp)
    (temp / 'catalog').mkdir(parents=True)
    (temp / 'history').mkdir()

    ids, shard_ids = [], []
    catalog_writers = {}
    catalog_buffers = defaultdict(list)
    catalog_counts = defaultdict(int)
    try:
        for batch in tqdm(
            pq.ParquetFile(data_files['catalog.parquet']).iter_batches(batch_size=500_000),
            desc='Разбиение каталога',
        ):
            frame = (
                with_region_key(pl.from_arrow(batch))
                .select('item_id', 'microcat_id', 'location_id', 'region_id', 'region_key')
                .join(mapping, on=SEGMENT, how='inner')
            )
            if frame.is_empty():
                continue
            ids.append(frame['item_id'].to_numpy())
            shard_ids.append(frame['shard_id'].to_numpy())
            write_partition(frame, catalog_writers, catalog_buffers, catalog_counts, temp / 'catalog')
    finally:
        close_partitions(catalog_writers, catalog_buffers, temp / 'catalog')
    item_ids = np.concatenate(ids)
    item_shards = np.concatenate(shard_ids)
    del ids, shard_ids
    order = np.argsort(item_ids, kind='stable')
    item_ids = item_ids[order]
    item_shards = item_shards[order]
    del order
    assert len(item_ids) and np.all(item_ids[1:] > item_ids[:-1])

    # ID отсортированы: searchsorted даёт соответствие item -> shard
    # без повторного hash join всех 18,7 млн объявлений для каждого блока.
    columns = ['user_id', 'item_id', 'event_type', 'event_time_offset_us']
    history_writers = {}
    history_buffers = defaultdict(list)
    history_counts = defaultdict(int)
    row_counts = {int(sid): 0 for sid in mapping['shard_id'].unique().to_list()}
    parquet = pq.ParquetFile(data_files['history.parquet'])
    try:
        for batch in tqdm(
            parquet.iter_batches(batch_size=500_000, columns=columns),
            total=int(np.ceil(parquet.metadata.num_rows / 500_000)),
            desc='Разбиение истории',
        ):
            frame = pl.from_arrow(batch).filter(
                (pl.col('event_time_offset_us') < TEST_CUTOFF) & pl.col('item_id').is_not_null()
            )
            items = frame['item_id'].to_numpy()
            position = np.searchsorted(item_ids, items)
            valid = (position < len(item_ids)) & (
                item_ids[np.minimum(position, len(item_ids) - 1)] == items
            )
            if not valid.any():
                continue
            shard = item_shards[position[valid]]
            frame = frame.filter(pl.Series(valid)).with_columns(pl.Series('shard_id', shard))
            counts = np.bincount(shard, minlength=N_SHARDS)
            for sid in row_counts:
                row_counts[sid] += int(counts[sid])
            write_partition(frame, history_writers, history_buffers, history_counts, temp / 'history')
    finally:
        close_partitions(history_writers, history_buffers, temp / 'history')
    # Пустой shard тоже должен иметь корректную схему parquet.
    for sid, count in row_counts.items():
        if count == 0:
            full_history.select(columns).limit(0).collect().write_parquet(
                temp / 'history' / f'{sid:02d}.parquet'
            )
    del item_ids, item_shards
    gc.collect()
    manifest = {'history_rows': {str(sid): n for sid, n in row_counts.items()}}
    (temp / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    if directory.exists():
        shutil.rmtree(directory)
    temp.rename(directory)
    print(f'История в shard: {sum(row_counts.values()):,} событий')
    return manifest

def mission_batches(q, max_missions=BATCH_MISSIONS):
    # В отличие от деления по строкам здесь все anchor одной mission
    # получают одинаковый контекст и один набор кандидатов.
    keys = q.select(MISSION_KEYS).unique().sort(MISSION_KEYS)
    keys = keys.with_row_index('_mission').with_columns(
        (pl.col('_mission') // max_missions).alias('_batch')
    ).drop('_mission')
    assigned = q.join(keys, on=MISSION_KEYS, how='inner')
    for batch in assigned.partition_by('_batch', maintain_order=True):
        yield batch.drop('_batch').sort('request_id')

def audit_short_lists(q, pred, contacts, k=10):
    short = q.join(pred, on='request_id', how='inner').filter(pl.col('item_ids').list.len() < k)
    if short.is_empty():
        return []
    available = (
        catalog.select('item_id', *SEGMENT)
        .join(short.select(SEGMENT).unique().lazy(), on=SEGMENT, how='semi')
        .group_by(SEGMENT).agg(pl.col('item_id').alias('items'))
        .collect(engine='streaming')
    )
    lookup = {(c, r): set(items) for c, r, items in available.iter_rows()}
    rows = []
    for qid, user, anchor, microcat, region, items in short.select(
        'request_id', 'user_id', 'anchor_item_id', *SEGMENT, 'item_ids'
    ).iter_rows():
        eligible = lookup.get((microcat, region), set()) - contacts.get(user, set()) - {anchor}
        assert len(eligible) < k and set(items) == eligible, (qid, len(items), len(eligible))
        rows.append({'request_id': qid, 'returned': len(items), 'eligible_count': len(eligible)})
    return rows

def ordered_predictions(raw_queries, predictions):
    assert raw_queries.height == predictions.height == predictions['request_id'].n_unique()
    ordered = raw_queries.select('request_id').join(predictions, on='request_id', how='left', maintain_order='left')
    assert ordered['item_ids'].null_count() == 0
    return ordered

def check_csv(path, ordered):
    """Сверяем каждую строку с parquet, не создавая словарь на 5 млн ID."""
    with Path(path).open('r', encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        assert next(reader) == ['request_id', 'item_ids']
        count = 0
        for row, (qid, items) in zip(reader, ordered.iter_rows(), strict=True):
            assert len(row) == 2 and row[0] == str(qid)
            assert [int(item) for item in row[1].split()] == items
            count += 1
        assert count == ordered.height

def export_answer(raw_queries, predictions, destination, max_bytes=None):
    ordered = ordered_predictions(raw_queries, predictions)
    temp = destination.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['request_id', 'item_ids'])
        for qid, items in ordered.iter_rows():
            assert len(items) <= 10 and len(set(items)) == len(items)
            writer.writerow([qid, ' '.join(map(str, items))])
    check_csv(temp, ordered)
    size = temp.stat().st_size
    if max_bytes is not None and size > max_bytes:
        raise ValueError(f'Размер {size:,} байт превышает лимит {max_bytes:,}.')
    temp.replace(destination)
    return size

def write_parquet_atomic(frame, path):
    temp = path.with_suffix('.tmp')
    frame.write_parquet(temp, compression='zstd')
    temp.replace(path)

def contacts_for(q):
    return {user: all_contacts[user] for user in q['user_id'].unique().to_list() if user in all_contacts}

def validate_batch(q, pred, contacts):
    assert q.height == pred.height == pred['request_id'].n_unique()
    validate_predictions(q, pred, contacts, k=10)
    return audit_short_lists(q, pred, contacts)


# ============================================================================
# Cached shard statistics
# ============================================================================


INFERENCE_ITEM_STATS = None

INFERENCE_POPULARITY = None

def prepare_item_stats(cutoff, path):
    t = pl.col('event_time_offset_us')
    event_types = {'views': 'view', 'favorites': 'favorite', 'contacts': 'first_text_message'}
    counts = (
        history.filter(t < cutoff)
        .select('user_id', 'item_id', 'event_type', 'event_time_offset_us')
        .group_by('item_id')
        .agg(
            t.min().alias('_first'),
            t.max().alias('_last'),
            *[
                ((pl.col('event_type') == event) & (t >= cutoff - h * US_PER_HOUR))
                .sum().alias(f'disc_{kind}_{h}h')
                for h in DISC_HOURS for kind, event in event_types.items()
            ],
            *[
                pl.col('user_id').filter(t >= cutoff - h * US_PER_HOUR)
                .n_unique().alias(f'disc_users_{h}h')
                for h in DISC_HOURS
            ],
        )
        .with_columns([
            pl.col(f'disc_{kind}_{24 * d}h').alias(f'item_{kind}_{d}d')
            for d in (1, 7) for kind in ('views', 'favorites', 'contacts', 'users')
        ])
    )
    counts.sink_parquet(path, compression='zstd')

@contextmanager
def shard_context(shard, shard_queries, directory, prepare=True):
    global history, catalog, INFERENCE_ITEM_STATS, INFERENCE_POPULARITY
    previous_history, previous_catalog = history, catalog
    try:
        history = pl.scan_parquet(directory / 'history' / f'{shard:02d}.parquet')
        catalog = pl.scan_parquet(directory / 'catalog' / f'{shard:02d}.parquet')
        if prepare:
            stats_path = directory / f'item_stats_{shard:02d}.parquet'
            if not stats_path.is_file():
                tmp = stats_path.with_suffix('.tmp')
                prepare_item_stats(TEST_CUTOFF, tmp)
                tmp.replace(stats_path)
            INFERENCE_ITEM_STATS = pl.scan_parquet(stats_path)
            # Резерв определяется по всей группе. После удаления запрещённых
            # объявлений первые K допустимых остаются теми же, что в малом батче.
            INFERENCE_POPULARITY = build_popularity_lists(
                shard_queries, TEST_CUTOFF, contacts_for(shard_queries), k=500
            )
        yield
    finally:
        INFERENCE_ITEM_STATS = None
        INFERENCE_POPULARITY = None
        history, catalog = previous_history, previous_catalog
        gc.collect()

def checkpoint_path(shard, q):
    request_keys = q.select(QUERY_COLS).sort('request_id').write_csv()
    fingerprint = hashlib.sha256(request_keys.encode()).hexdigest()[:20]
    return CHECKPOINT_DIR / f'shard_{shard:02d}_{fingerprint}.parquet'

def predict_batch(q):
    contacts = contacts_for(q)
    results, stats = frozen_intent_predict(
        q, TEST_CUTOFF, contacts=contacts, k=10, include_controls=False
    )
    pred = results['rrf_direct_100']
    short = audit_short_lists(q, pred, contacts)
    return pred, stats, short

# ============================================================================
# Standalone CLI: load saved models, compute predictions and export CSV
# ============================================================================


def load_models(directory):
    """Check the frozen feature schema before allowing any inference."""
    global FROZEN_DIR, FROZEN_CONFIG, seen_models, disc_models, joint_models, scale_booster
    FROZEN_DIR = Path(directory)
    missing = [name for name in (*MODEL_FILES, 'config.json') if not (FROZEN_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing trained artifacts in {FROZEN_DIR}: {missing}')
    FROZEN_CONFIG = json.loads((FROZEN_DIR / 'config.json').read_text(encoding='utf-8'))
    expected = {
        'primary': 'rrf_direct_100', 'seen_trees': 40, 'discovery_view_trees': 100,
        'discovery_contact_trees': 100, 'joint_trees': 60, 'direct_trees': 100,
        'rrf_c': 20, 'graph_k': DISC_GRAPH_K, 'pop_k': DISC_POP_K,
        'recommendations': 10, 'seen_features': SEEN_FEATURES,
        'discovery_features': DISC_FEATURES, 'joint_features': JOINT_FEATURES,
        'direct_features': SCALE_FEATURES,
    }
    for key, value in expected.items():
        if FROZEN_CONFIG.get(key) != value:
            raise ValueError(f'Incompatible model configuration: {key}')
    models = {}
    for name, features, count in (
        ('seen', SEEN_FEATURES, 40),
        ('discovery_view', DISC_FEATURES, 100),
        ('discovery_contact', DISC_FEATURES, 100),
        ('joint', JOINT_FEATURES, 60),
        ('direct', SCALE_FEATURES, 100),
    ):
        booster = lgb.Booster(model_file=str(FROZEN_DIR / f'{name}.txt'))
        if booster.feature_name() != features or booster.current_iteration() != count:
            raise ValueError(f'Incompatible feature schema or tree count: {name}')
        models[name] = booster
        print(f'Loaded {name}: {count} trees, {len(features)} features', flush=True)
    seen_models = {'lambdarank': models['seen']}
    disc_models = {'y_view': models['discovery_view'], 'y_contact': models['discovery_contact']}
    joint_models = {'joint_ltr': models['joint']}
    scale_booster = models['direct']


def load_data(directory, archive, split):
    """Resolve required parquet paths, optionally extracting the supplied ZIP."""
    global data_files, catalog, history, full_catalog, full_history, item_dtype
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    required = ['catalog.parquet', 'history.parquet']
    if split in ('main', 'both'):
        required.append('requests.parquet')
    if split in ('extra', 'both'):
        required.append('requests_extra.parquet')
    data_files = {}
    for name in required:
        matches = sorted(directory.rglob(name))
        if len(matches) > 1:
            raise ValueError(f'Ambiguous input {name}: {matches}')
        if matches:
            data_files[name] = matches[0]
    missing = [name for name in required if name not in data_files]
    if missing:
        if archive is None:
            raise FileNotFoundError(f'Missing {missing} under {directory}; supply --archive or --data-dir')
        with zipfile.ZipFile(archive) as z:
            for name in missing:
                members = [x for x in z.namelist() if Path(x).name == name]
                if len(members) != 1:
                    raise ValueError(f'Expected exactly one {name} in the ZIP')
                path = directory / name
                temporary = path.with_suffix('.tmp')
                with z.open(members[0]) as source, temporary.open('wb') as target:
                    shutil.copyfileobj(source, target, length=16 * 1024**2)
                temporary.replace(path)
                data_files[name] = path
    catalog = with_region_key(pl.scan_parquet(data_files['catalog.parquet'])).select(
        'item_id', 'microcat_id', 'location_id', 'region_id', 'region_key'
    )
    history = pl.scan_parquet(data_files['history.parquet'])
    full_catalog, full_history = catalog, history
    item_dtype = catalog.collect_schema()['item_id']


def read_queries(name):
    q = pl.scan_parquet(data_files[name]).select(QUERY_COLS).collect(engine='streaming')
    if q.is_empty() or q['request_id'].n_unique() != q.height:
        raise ValueError(f'Empty or duplicate requests: {name}')
    if any(q.null_count().row(0)):
        raise ValueError(f'Null request fields: {name}')
    if q['anchor_view_offset_us'].max() >= TEST_CUTOFF:
        raise ValueError(f'Anchor at or after cutoff: {name}')
    return q


def read_reference(path, raw):
    """Optional accepted answer, for equivalence checking or explicit reuse."""
    with Path(path).open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader) != ['request_id', 'item_ids']:
            raise ValueError('Invalid reference CSV header')
        rows = [(qid, [int(i) for i in items.split()]) for qid, items in reader]
    frame = pl.DataFrame(rows, schema={'request_id': pl.String, 'item_ids': pl.List(item_dtype)}, orient='row')
    frame = frame.with_columns(pl.col('request_id').cast(raw.schema['request_id']))
    ordered = ordered_predictions(raw, frame)
    check_csv(path, ordered)
    return frame


def verify_reference(pred, expected):
    matched = pred.join(expected.rename({'item_ids': 'expected'}), on='request_id', how='inner')
    matches = sum(a == b for a, b in matched.select('item_ids', 'expected').iter_rows())
    print(f'Reference check: {matches}/{matched.height} exact top-10 matches', flush=True)
    if matches != matched.height or matched.height != expected.height:
        raise RuntimeError('Reference top-10 mismatch; no existing answer was overwritten.')


def compute_data_key():
    digest = hashlib.sha256(b'avito-data-v1')
    for name in sorted(data_files):
        digest.update(name.encode())
        hash_file(data_files[name], digest)
    return digest.hexdigest()


def run(args):
    global all_contacts, CHECKPOINT_DIR, N_SHARDS, BATCH_MISSIONS, PREDICT_THREADS
    tick = perf_counter()
    if not (1 <= args.shards <= 256 and args.batch_missions >= 1 and args.threads >= 1):
        raise ValueError('Require 1–256 shards and positive batch/threads')
    N_SHARDS = args.shards
    BATCH_MISSIONS = args.batch_missions
    PREDICT_THREADS = args.threads
    output = Path(args.output_dir)
    work = Path(args.work_dir)
    output.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    load_models(args.models_dir)
    load_data(args.data_dir, args.archive, args.split)
    main_q = read_queries('requests.parquet') if args.split in ('main', 'both') else None
    extra_q = read_queries('requests_extra.parquet') if args.split in ('extra', 'both') else None
    raw = extra_q if extra_q is not None else main_q
    if main_q is not None and extra_q is not None:
        if not main_q.join(extra_q, on=QUERY_COLS, how='anti').is_empty():
            raise ValueError('Main requests are not a subset of extra requests')
    q = enrich_queries(raw)
    if q.height != raw.height:
        raise ValueError('Catalog join changed request count')
    all_contacts = load_contacts(q, TEST_CUTOFF, source=full_history)

    reference = None
    if args.reference_csv is not None:
        if main_q is None:
            raise ValueError('--reference-csv requires --split main or both')
        reference = read_reference(args.reference_csv, main_q)
        validate_batch(enrich_queries(main_q), reference, contacts_for(main_q))
    if args.reuse_main and reference is None:
        raise ValueError('--reuse-main requires --reference-csv')

    # Fingerprint source data and weights, not just filenames. Old checkpoints
    # cannot silently mix with outputs from another configuration or code revision.
    data_key = compute_data_key()
    model_key = model_fingerprint()
    code_key = hash_file(Path(__file__)).hexdigest()
    shard_map, loads = make_shard_map(q, n_shards=N_SHARDS)
    layout_key = hashlib.sha256(
        ('partitions-v3:' + data_key + ':' + code_key + ':' + shard_map.sort(SEGMENT).write_csv()).encode()
    ).hexdigest()[:20]
    partition_dir = work / f'partitions_{layout_key}'
    cp_key = hashlib.sha256(
        f'{data_key}:{model_key}:{code_key}:{layout_key}:{BATCH_MISSIONS}:{args.threads}:{args.reuse_main}:{args.probe_size}'.encode()
    ).hexdigest()[:20]
    CHECKPOINT_DIR = (Path(args.checkpoint_dir) if args.checkpoint_dir else work / 'checkpoints') / cp_key
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    work_q = q.join(shard_map, on=SEGMENT, how='inner')
    assert work_q.height == q.height
    todo = work_q
    if args.reuse_main:
        todo = todo.join(reference.select('request_id'), on='request_id', how='anti')
    print(f'Requests: {q.height:,}; to compute: {todo.height:,}; shards: {sum(n > 0 for n in loads)}')
    print(f'Checkpoints: {CHECKPOINT_DIR}', flush=True)
    # Even when reusing the accepted CSV, verify a small deterministic sample
    # with the actual saved weights and current feature pipeline.
    if reference is not None and args.probe_size > 0:
        marker = CHECKPOINT_DIR / 'reference_check.json'
        ref_key = hash_file(args.reference_csv).hexdigest()
        if not marker.is_file() or json.loads(marker.read_text()).get('reference_sha256') != ref_key:
            prepare_partitions(shard_map, partition_dir)
            sample = work_q.join(reference.select('request_id'), on='request_id', how='semi')
            # Probe a small number of populated shards to avoid repeatedly building
            # expensive statistics for dozens of shards during the smoke test.
            probe_shards = sample.group_by('shard_id').len().sort(
                ['len', 'shard_id'], descending=[True, False]
            )['shard_id'].head(2).to_list()
            sample = pl.concat([
                sample.filter(pl.col('shard_id') == sid).sort('request_id').head(
                    max(1, args.probe_size // len(probe_shards))
                ) for sid in probe_shards
            ])
            predictions = []
            for sid in sorted(sample['shard_id'].unique().to_list()):
                shard_q = work_q.filter(pl.col('shard_id') == sid).drop('shard_id')
                probe = sample.filter(pl.col('shard_id') == sid).drop('shard_id')
                with shard_context(sid, shard_q, partition_dir):
                    for batch in mission_batches(probe, BATCH_MISSIONS):
                        pred, _, _ = predict_batch(batch)
                        predictions.append(pred)
            verify_reference(pl.concat(predictions), reference.join(sample.select('request_id'), on='request_id', how='semi'))
            marker.write_text(json.dumps({'reference_sha256': ref_key}), encoding='utf-8')
    if args.reuse_main and args.probe_size <= 0:
        raise ValueError('Reusing the accepted answer requires a positive --probe-size')

    paths = []
    completed = 0 if not args.reuse_main else reference.height
    if todo.height:
        manifest = prepare_partitions(shard_map, partition_dir)
        for sid in sorted(todo['shard_id'].unique().to_list()):
            shard_q = work_q.filter(pl.col('shard_id') == sid).drop('shard_id')
            pending_q = todo.filter(pl.col('shard_id') == sid).drop('shard_id')
            nrows = manifest['history_rows'][str(sid)]
            batch_size = min(BATCH_MISSIONS, 200 if nrows > 6_000_000 else 400)
            batches = [(batch, checkpoint_path(sid, batch)) for batch in mission_batches(pending_q, batch_size)]
            # Always prepare cached stats: even a corrupted checkpoint may need recalculation.
            with shard_context(sid, shard_q, partition_dir):
                for batch, path in batches:
                    t = perf_counter()
                    if path.is_file():
                        try:
                            pred = pl.read_parquet(path)
                            validate_batch(batch, pred, contacts_for(batch))
                        except Exception as exc:
                            print(f'Invalid checkpoint {path.name}: {exc}; recomputing', flush=True)
                            path.unlink(missing_ok=True)
                    if not path.is_file():
                        pred, _, _ = predict_batch(batch)
                        write_parquet_atomic(pred, path)
                    paths.append(path)
                    completed += batch.height
                    print(f'{completed:,}/{q.height:,} ({completed/q.height:.1%}), shard {sid:02d}, '
                          f'{perf_counter()-t:.1f}s', flush=True)
                    del pred
                    gc.collect()
            del batches, pending_q, shard_q
            gc.collect()
    parts = [reference] if args.reuse_main else []
    if paths:
        parts.append(pl.scan_parquet(paths).collect(engine='streaming'))
    if not parts:
        raise RuntimeError('No predictions produced')
    predictions = pl.concat(parts)
    # Validate exactly one result per input key and all eligibility constraints.
    ordered_predictions(raw, predictions)
    validate_predictions(q, predictions, all_contacts, k=10)
    audit_short_lists(q, predictions, all_contacts)
    if main_q is not None:
        main_pred = predictions.join(main_q.select('request_id'), on='request_id', how='semi')
        if reference is not None:
            verify_reference(main_pred, reference)
        destination = output / 'answer.csv'
        if destination.exists() and args.reuse_main:
            check_csv(destination, ordered_predictions(main_q, main_pred))
            size = destination.stat().st_size
            if size > 5_000_000:
                raise ValueError('Main answer exceeds 5 MB')
        else:
            size = export_answer(main_q, main_pred, destination, max_bytes=5_000_000)
        print(f'{destination}: {size:,} bytes')
    if extra_q is not None:
        size = export_answer(extra_q, predictions, output / 'answer_extra.csv')
        print(f'{output / "answer_extra.csv"}: {size:,} bytes')
    report = {'requests': q.height, 'model_key': model_key, 'data_key': data_key,
              'code_key': code_key, 'split': args.split, 'reused_main': bool(args.reuse_main),
              'seconds': round(perf_counter()-tick, 2)}
    report_path = output / f'inference_{args.split}_report.json'
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Finished in {report["seconds"]:.1f}s', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--archive', type=Path, help='Optional original public_dataset.zip')
    parser.add_argument('--models-dir', type=Path, default=Path(__file__).resolve().parent / 'models')
    parser.add_argument('--output-dir', type=Path, default=Path('output'))
    parser.add_argument('--work-dir', type=Path, default=Path('work'))
    parser.add_argument('--checkpoint-dir', type=Path, help='Persistent checkpoint root (default: work/checkpoints)')
    parser.add_argument('--split', choices=['main', 'extra', 'both'], default='both')
    parser.add_argument('--batch-missions', type=int, default=400)
    parser.add_argument('--shards', type=int, default=64)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--reference-csv', type=Path, help='Optional accepted main CSV for exact comparison')
    parser.add_argument('--probe-size', type=int, default=32)
    parser.add_argument('--reuse-main', action='store_true', help='Explicitly reuse validated main CSV; default recomputes')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
