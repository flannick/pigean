"""Optional evidence sharing across native HuGE windows and guarded secondary signals.

Neither rule changes the QC or power-estimation pass. A shared lead is a candidate
source of genes but contributes no independent signal posterior.
"""
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.special import ndtri

from .ld_reference import LEAD_P, MAX_PAIR_BP

Z_THRESHOLD = -ndtri(LEAD_P / 2)
MAX_DISCREPANCY = 2.0
P_FLOOR = 1e-250


def prediction_bound(x, y, z):
    """Conservative residual denominator and maximum prediction over unknown signs.

    Rows of x and y are centered unit-length dosage vectors. The empirical
    influence of each person includes restandardizing the predictor and tag.
    By the triangle inequality, the sum of uncertainty contributions bounds
    their joint standard deviation even when directions are unknown.
    """
    gram = x @ x.T
    if np.linalg.eigvalsh(gram)[0] < 1e-8:
        return None
    dual = np.linalg.solve(gram, x)
    coef = dual @ y
    residual = y - coef @ x
    variance = residual @ residual
    if variance < 1e-10:
        return None
    influence = dual * residual + 0.5 * coef[:, None] * (x*x - y*y)
    error = np.linalg.norm(influence, axis=1)
    return abs(coef) @ z, np.sqrt(variance + (error @ z)**2)


def tag_scores(lead, tags, z, target_z):
    """Absolute dosage correlation and excess above a one-source LD prediction."""
    r = np.clip(tags @ lead, -1., 1.)
    influence = tags * lead - 0.5 * r[:, None] * (tags*tags + lead*lead)
    variance = np.einsum('ij,ij->i', influence, influence)
    scale = np.sqrt(np.maximum(1e-12, 1 - r*r + z*z*variance))
    return abs(r), (target_z - abs(r)*z) / scale


def allocate(base, others):
    """Keep one BF budget, bounding secondary mass even if tags repeat."""
    total = sum(base.values())
    if not total:
        return base
    profile = {g: v / total for g,v in base.items()}
    shared = {}
    strongest = 0.
    for r2, window in others:
        mass = sum(window.values())
        if not mass:
            continue
        strongest = max(strongest, r2)
        for gene, value in window.items():
            shared[gene] = max(shared.get(gene, 0.), r2 * value / mass)
    divisor = max(1., sum(shared.values()) / strongest) if strongest else 1.
    for gene, value in shared.items():
        if value > 0:
            profile[gene] = max(profile.get(gene, 0.), value / divisor)
    norm = sum(profile.values())
    return {gene: value * total / norm for gene, value in profile.items()}


def share_columns(rows, cols, values, groups):
    """Replace anchor columns after mapping gene names to common row IDs."""
    affected = set(groups)
    for secondaries in groups.values():
        affected.update(secondaries)
    profiles = defaultdict(lambda: defaultdict(float))
    for row, col, value in zip(rows, cols, values):
        if col in affected:
            profiles[col][row] += value
    keep = ~np.isin(cols, list(groups))
    result = [list(np.asarray(s)[keep]) for s in (rows, cols, values)]
    for anchor, children in groups.items():
        pooled = allocate(profiles[anchor], [(r2, profiles[j]) for j,r2 in children.items()])
        for gene, value in pooled.items():
            result[0].append(gene)
            result[1].append(anchor)
            result[2].append(value)
    return result


@dataclass
class SignalPlan:
    # Keys are indices into post-QC chromosome arrays. Split children follow
    # their own parent immediately, avoiding reassignment by intervening leads.
    groups: dict
    links: dict = field(default_factory=dict)
    children: dict = field(default_factory=dict)
    pending: int | None = None

    def take(self, index):
        self.pending = self.children.get(index)
        return self.groups.pop(index)


def _secondary(i, calls, kept, pos, p, lookup):
    if p[i] <= P_FLOOR or any(j != i and abs(pos[j]-pos[i]) <= MAX_PAIR_BP
                              and p[j] <= p[i] for j in calls):
        return None, None, 'ineligible'
    candidates = [j for j in calls[i] if p[i] < p[j] <= LEAD_P and lookup(j).status == 'matched']
    if not candidates:
        return None, None, 'no_candidate'
    z = -ndtri(p[i]/2)
    target = -ndtri(p[candidates]/2)
    a = lookup(i).vectors[0]
    _, score = tag_scores(a, np.stack([lookup(j).vectors[0] for j in candidates]), z, target)
    winner = int(score.argmax())
    j = candidates[winner]
    if score[winner] < Z_THRESHOLD:
        return j, score[winner], 'below'
    local = [k for k in kept if k != i and min(abs(pos[k]-pos[i]), abs(pos[k]-pos[j])) <= MAX_PAIR_BP]
    if any(lookup(k).status != 'matched' or p[k] <= P_FLOOR for k in local):
        return j, None, 'missing_neighbor'
    b = lookup(j).vectors[0]
    predictors = [i] + local
    bound = prediction_bound(np.stack([lookup(k).vectors[0] for k in predictors]),
                             b, -ndtri(p[predictors]/2))
    if bound is None:
        return j, None, 'singular'
    excess = (target[winner] - bound[0]) / bound[1]
    return j, excess, 'split' if excess >= Z_THRESHOLD else 'neighbor'


def plan_signals(panel, chrom, pos, p, freq, identities, mask_for, precise, split):
    """Plan non-transitive discounts, then optionally partition native masks."""
    # Import on demand so that audit-only users do not pay inference costs.
    from .ld_reference import native_groups
    calls = native_groups(p, mask_for)
    plan = SignalPlan(dict(calls))
    counts = panel.counts
    cache = {}

    def lookup(i):
        if i not in cache:
            rsid, alleles = identities[i] if identities is not None else (None, None)
            cache[i] = panel.lookup(chrom, pos[i], freq=freq[i] if freq is not None else None,
                                    rsid=rsid, alleles=alleles)
        return cache[i]

    def source_p(i):
        # Extra precision only informs LD. Native grouping keeps its normal floor.
        return precise.get(int(pos[i]), p[i]) if p[i] == P_FLOOR else p[i]

    z = {i: -ndtri(source_p(i)/2) for i in calls}
    kept = []
    for i in sorted(calls, key=lambda i: (source_p(i), pos[i])):
        m = lookup(i)
        counts['leads'] += 1
        counts[m.status] += 1
        if freq is not None and np.isfinite(freq[i]) and (m.vectors or m.status == 'maf_mismatch'):
            counts['maf_compared'] += 1
        best = None
        if m.status == 'matched' and source_p(i) != P_FLOOR and np.isfinite(z[i]):
            for j in kept:
                if source_p(j) == P_FLOOR or not 0 < abs(pos[i]-pos[j]) <= MAX_PAIR_BP or z[j] <= z[i]:
                    continue
                if lookup(j).status != 'matched':
                    counts['unknown_pairs'] += 1
                    continue
                counts['usable_pairs'] += 1
                r, delta = tag_scores(lookup(j).vectors[0], m.vectors[0][None, :], z[j], z[i])
                if r[0]*z[j] >= Z_THRESHOLD and abs(delta[0]) <= MAX_DISCREPANCY:
                    if best is None or abs(delta[0]) < abs(best[2]):
                        best = j, r[0]**2, delta[0]
        if best is None:
            kept.append(i)
        else:
            plan.links[i] = best
            counts['discounted'] += 1

    for i, members in calls.items():
        m = lookup(i)
        j, excess, reason = None, None, 'off'
        if split and i not in plan.links and m.status == 'matched':
            j, excess, reason = _secondary(i, calls, kept, pos, p, lookup)
            if reason == 'split':
                a, b = m.vectors[0], lookup(j).vectors[0]
                def belongs(k):
                    v = lookup(k)
                    return v.status == 'matched' and abs(v.vectors[0] @ b) > abs(v.vectors[0] @ a)
                child = np.array([belongs(k) for k in members])
                if not child.any() or child.all() or j not in members[child] or i in members[child]:
                    reason = 'ambiguous_partition'
                else:
                    plan.groups[i], plan.groups[j] = members[~child], members[child]
                    plan.children[i] = j
                    counts['split'] += 1
        if panel.qc is not None:
            anchor, r2, delta = plan.links.get(i, (None, 'NA', 'NA'))
            f = freq[i] if freq is not None else None
            panel.qc.writerow([chrom, int(pos[i]), p[i], len(members), m.status,
                               'NA' if f is None or not 0 <= f <= 1 else min(f,1-f),
                               ','.join(f'{v:.8g}' for v in m.mafs) or 'NA',
                               int(pos[anchor]) if anchor is not None else 'NA', r2, 'NA',
                               delta, int(pos[j]) if j is not None else 'NA',
                               excess if excess is not None else 'NA', reason])
    return plan
