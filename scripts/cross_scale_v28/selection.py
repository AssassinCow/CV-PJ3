"""Deterministic development-only selection, independent of test counts."""


def rounded(row):
    return {k: round(v, 12) if isinstance(v, float) else v for k, v in row.items()}


def select(history):
    rows = [rounded({'block': h['block'], 'raw_BCE': h['summary']['raw']['BCE'],
                     'raw_BA': h['summary']['raw']['BA'], 'G_BA': h['summary']['G']['BA'],
                     'G_AUC': h['summary']['G']['AUC']}) for h in history]
    keys = {'RAW_BCE': lambda r: (r['raw_BCE'], r['block']),
            'RAW_BA': lambda r: (-r['raw_BA'], r['raw_BCE'], r['block']),
            'G_BA': lambda r: (-r['G_BA'], -r['G_AUC'], r['raw_BCE'], r['block']),
            'G_AUC': lambda r: (-r['G_AUC'], -r['G_BA'], r['raw_BCE'], r['block'])}
    roles = {name: min(rows, key=key) for name, key in keys.items()}
    roles['END'] = next(r for r in rows if r['block'] == 40)
    pool = {r['block']: r for r in roles.values()}
    def dominates(a, b):
        names = ('raw_BA', 'G_BA', 'G_AUC')
        return all(a[k] >= b[k] for k in names) and any(a[k] > b[k] for k in names)
    frontier = [r for r in pool.values() if not any(dominates(t, r) for t in pool.values())]
    primary = min(frontier, key=lambda r: (r['raw_BCE'], -r['G_BA'], -r['G_AUC'], r['block']))
    return {'roles': roles, 'primary_block': primary['block'], 'pool_blocks': sorted(pool),
            'pareto_blocks': sorted(r['block'] for r in frontier)}


def bn_choice(raw, cma):
    fields = [('raw', 'BA', 1), ('G', 'BA', 1), ('G', 'AUC', 1), ('raw', 'BCE', -1)]
    delta = [direction*(round(cma[condition][metric], 12)-round(raw[condition][metric], 12))
             for condition, metric, direction in fields]
    if all(d >= 0 for d in delta) and any(d > 0 for d in delta):
        return {'state': 'CMA', 'reason': 'four_metric_dominance'}
    # Pre-registered deployment protection, not proof of tail-batch causation.
    if delta[1] >= .03-1e-12 and delta[0] >= -.005-1e-12 and delta[2] >= -.0025-1e-12:
        return {'state': 'CMA', 'reason': 'processing_risk_guard',
                'raw_BCE_change': -delta[3], 'G_BA_change': delta[1],
                'raw_BA_change': delta[0], 'G_AUC_change': delta[2]}
    return {'state': 'raw', 'reason': 'preserve_raw_with_explicit_tradeoff'}


def cma_preferred(raw, cma):
    return bn_choice(raw, cma)['state'] == 'CMA'
