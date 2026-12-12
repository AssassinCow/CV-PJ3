"""Architecture evaluation and submission selection remain separate."""
from scripts.cross_scale_v28.selection import bn_choice


def select(history):
    if [record['block'] for record in history] != list(range(1, 51)):
        raise RuntimeError('Selection requires all50 blocks')
    records = [{'block': item['block'], 'raw_BA': round(item['summary']['raw']['BA'], 12),
                'raw_BCE': round(item['summary']['raw']['BCE'], 12),
                'G_BA': round(item['summary']['G']['BA'], 12),
                'G_AUC': round(item['summary']['G']['AUC'], 12)} for item in history]
    keys = {'RAW_BCE': lambda row: (row['raw_BCE'], row['block']),
            'RAW_BA': lambda row: (-row['raw_BA'], row['raw_BCE'], row['block']),
            'G_BA': lambda row: (-row['G_BA'], -row['G_AUC'], row['raw_BCE'], row['block']),
            'G_AUC': lambda row: (-row['G_AUC'], -row['G_BA'], row['raw_BCE'], row['block'])}
    roles = {name: min(records, key=key) for name, key in keys.items()}
    roles['END'] = records[-1]
    roles['REFERENCE7000'] = records[39]
    late = records[30:50]
    best = {name: max(row[name] for row in late) for name in ('raw_BA', 'G_BA', 'G_AUC')}
    eligible = [row for row in late if row['raw_BA'] >= best['raw_BA']-.01-1e-12
                and row['G_BA'] >= best['G_BA']-.02-1e-12
                and row['G_AUC'] >= best['G_AUC']-.005-1e-12]
    def dominates(first, second):
        names = ('raw_BA', 'G_BA', 'G_AUC')
        return all(first[name] >= second[name] for name in names) and any(first[name] > second[name] for name in names)
    frontier = [row for row in eligible if not any(dominates(other, row) for other in eligible)]
    primary = min(frontier, key=lambda row: (row['raw_BCE'], -row['G_AUC'], -row['G_BA'], row['block'])) if frontier else None
    pool = {row['block'] for row in roles.values()}
    if primary:
        pool.add(primary['block'])
    return {'roles': roles, 'primary_block': primary['block'] if primary else None,
            'eligible_blocks': [row['block'] for row in eligible],
            'pareto_blocks': [row['block'] for row in frontier], 'pool_blocks': sorted(pool),
            'primary_window': [31, 50], 'late_best': best,
            'empty_eligible_action': 'no_automatic_primary_review_frozen_tradeoffs_before_test'}
