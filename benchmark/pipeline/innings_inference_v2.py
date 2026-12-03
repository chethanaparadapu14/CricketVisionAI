"""Conservative innings-reset candidates from cached OCR; no video/model inference.

Development heuristics for conventional cricket broadcasts. A supported reset is
not a verified innings transition; review before using it as a tracker boundary.
"""
from collections import Counter
import re
import pandas as pd
from scoreboard_pipeline import (
    format_aware_selection, prepare_temporal_observations, stabilize_scores,
    extract_match_label, extract_target_runs,
)

COLUMNS = ['timestamp','previous_timestamp','score_before','score_after',
           'run_drop','wicket_drop','progression_states','progression_span',
           'old_score_return','target_support','terminal_support',
           'label_before','label_after','label_swap','status']


def _target_v1(texts):
    value = extract_target_runs(texts)
    if value is not None:
        return value
    for text in texts:
        m = re.search(r'\bTARGET\s*[:=-]?\s*(\d{1,3})\b', str(text).upper())
        if m:
            return int(m.group(1))
    return None



def _target(texts):

    # Preserve existing V1 recognition
    explicit = _target_v1(texts)

    if explicit is not None:
        return explicit

    tokens = [
        str(x).strip().upper()
        for x in texts
    ]

    # Require an explicit TARGET marker
    if "TARGET" not in tokens:
        return None

    # Consider standalone canonical 2-3 digit numbers
    values = {
        int(x)
        for x in tokens
        if re.fullmatch(r"[1-9]\d{1,2}", x)
    }

    # Reject ambiguous numerical evidence
    if len(values) != 1:
        return None

    return next(iter(values))


def _dominant_label(rows):
    counts = Counter(r['label'] for r in rows if r['label'])
    if not counts:
        return None
    label, count = counts.most_common(1)[0]
    return label if count >= 2 and count / sum(counts.values()) >= .7 else None


def propose_from_states(stable_scores, records, *, lookahead=60.,
                        evidence_window=45., min_run_drop=25,
                        max_reset_runs=40, max_reset_wickets=2, allow_chase_corroboration=False):
    """Return candidate table; use only supported candidates for later review."""
    chase_audit = []
    states = sorted(stable_scores, key=lambda s: s['timestamp'])
    evidence = []
    for r in sorted(records, key=lambda r: r['timestamp']):
        texts = r.get('ocr_text') or []
        evidence.append({'timestamp': float(r['timestamp']),
                         'label': extract_match_label(texts),
                         'target': _target(texts),
                         'all_out': any(re.fullmatch(r'ALL\s*OUT', str(x).strip().upper()) for x in texts)})
    rows = []
    previous = None
    last_review = None
    for i, state in enumerate(states):
        t, r, w = float(state['timestamp']), int(state['runs']), int(state['wickets'])
        if previous is None:
            previous = state
            continue
        p, pr, pw = float(previous['timestamp']), int(previous['runs']), int(previous['wickets'])
        reset = (pr-r >= min_run_drop and w <= pw and r <= max_reset_runs
                 and w <= max_reset_wickets and (pr >= 40 or pw >= 3))
        if not reset:
            if r >= pr and w >= pw:
                previous = state
                last_review = None
            continue
        # Avoid repeated reports of the same low-score episode after an abstention.
        if last_review is not None and t-last_review < lookahead:
            continue
        future = [s for s in states[i+1:] if s['timestamp'] <= t+lookahead]
        last = (r,w)
        distinct = {last}
        last_time = t
        old_return = False
        for s in future:
            rr, ww = int(s['runs']), int(s['wickets'])
            tt = float(s['timestamp'])
            if (rr,ww) == (pr,pw) and tt-t <= 25 and len(distinct) < 3:
                old_return = True
                break
            if rr >= last[0] and ww >= last[1] and ww-last[1] <= 2:
                if (rr,ww) != last:
                    distinct.add((rr,ww))
                    last = (rr,ww)
                    last_time = tt
        # Target evidence must match the last stable total + 1. Do not infer DLS targets.
        near = [x for x in evidence if max(p, t-evidence_window) <= x['timestamp'] <= t+5]
        target_support = sum(x['target'] == pr+1 for x in near)
        terminal_support = pw == 10 or sum(x['all_out'] for x in near if x['timestamp'] < t) >= 2
        before = _dominant_label([x for x in evidence if t-evidence_window <= x['timestamp'] < t])
        after = _dominant_label([x for x in evidence if t <= x['timestamp'] <= t+evidence_window])
        swap = bool(before and after and before.split(' v ')[::-1] == after.split(' v ') and before != after)
        persistent = len(distinct) >= 3 and last_time-t >= 5
        corroborated = target_support >= 2 or terminal_support or swap
        if (
            allow_chase_corroboration
            and not corroborated
            and persistent
            and not old_return
        ):
            corroborated = chase_corroboration(
                records, p, pr, pw, t, r, w,
                future, lookahead, chase_audit
            )

        supported = persistent and corroborated and not old_return
        status = 'Supported candidate' if supported else ('Possible replay' if old_return else 'Review required')
        rows.append(dict(timestamp=t, previous_timestamp=p, score_before=f'{pr}-{pw}', score_after=f'{r}-{w}',
                         run_drop=pr-r,wicket_drop=pw-w,progression_states=len(distinct),
                         progression_span=round(last_time-t,3),old_score_return=old_return,
                         target_support=target_support,terminal_support=terminal_support,
                         label_before=before,label_after=after,label_swap=swap,status=status))
        if supported:
            previous = state
            last_review = None
        else:
            last_review = t
    result = pd.DataFrame(rows, columns=COLUMNS)
    result.attrs["chase_corroboration_audit"] = chase_audit
    return result


def infer_innings_boundaries(records, score_format, **kwargs):
    if score_format not in ('R-W','W-R'):
        raise ValueError('Resolve score format before innings inference')
    corrected = [format_aware_selection(r, score_format) for r in records]
    observations = prepare_temporal_observations(corrected, score_format)
    stable = stabilize_scores(observations)
    candidates = propose_from_states(stable, corrected, **kwargs)
    supported = candidates[candidates.status == 'Supported candidate']
    return {'stable_scores': stable, 'candidates_df': candidates,
            'proposed_boundaries': supported.timestamp.tolist(),
            'status': 'Review required' if not candidates.empty and (candidates.status != 'Supported candidate').any()
                      else ('Supported candidates available' if not supported.empty else 'No supported transition observed')}


import re
import ast
from collections import Counter

CHASE = re.compile('\\b([A-Z][A-Z ]{1,35}?)\\s+(?:NEED|NEEDS|REQUIRE|REQUIRES)\\s+(\\d{1,3})\\s+RUNS?\\s+(?:OFF|FROM|IN)\\s+(\\d{1,3})\\s+BALLS?\\b')

def tokens(record):
    return [str(x).strip().upper() for x in record.get('ocr_text', [])]

def team_score(record):
    raw = str(record.get('raw_score') or '')
    match = re.fullmatch('\\s*(\\d{1,3})\\s*[-/–—]\\s*(\\d{1,2})\\s*', raw)
    if not match:
        return None
    runs, wickets = map(int, match.groups())
    if wickets > 10:
        return None
    score = f'{runs}\\s*[-/–—]\\s*{wickets}'
    texts = tokens(record)
    teams = set()
    for index, text in enumerate(texts):
        attached = re.fullmatch(f'([A-Z]{{2,4}})\\s*{score}', text)
        if attached:
            teams.add(attached.group(1))
        if re.fullmatch('[A-Z]{2,4}', text) and index + 1 < len(texts) and re.fullmatch(score, texts[index + 1]):
            teams.add(text)
    if len(teams) != 1:
        return None
    return (next(iter(teams)), runs, wickets)

def chase_observation(record):
    identity = team_score(record)
    if identity is None:
        return None
    team, runs, wickets = identity
    matches = set()
    for text in tokens(record):
        for match in CHASE.finditer(text):
            name = match.group(1).replace(' ', '')
            if not name.startswith(team):
                continue
            needed = int(match.group(2))
            balls = int(match.group(3))
            if needed <= 0 or not 0 <= balls <= 300:
                continue
            matches.add((needed, balls))
    if len(matches) != 1:
        return None
    needed, balls = next(iter(matches))
    return {'timestamp': float(record['timestamp']), 'team': team, 'runs': runs, 'wickets': wickets, 'runs_needed': needed, 'balls_remaining': balls, 'derived_target': runs + needed}

def chase_corroboration(records, p, pr, pw, t, r, w, future, lookahead, audit):

    def reject(reason):
        audit.append({'timestamp': t, 'accepted': False, 'reason': reason})
        return False
    before = []
    for row in records:
        ts = float(row['timestamp'])
        if p - 30 <= ts < t:
            identity = team_score(row)
            if identity is not None:
                before.append(identity[0])
    counts = Counter(before)
    if not counts:
        return reject('Missing previous batting team')
    previous_team, count = counts.most_common(1)[0]
    if count < 3 or count / len(before) < 0.8:
        return reject('Uncertain previous batting team')
    observations = []
    for row in records:
        ts = float(row['timestamp'])
        if t <= ts <= t + lookahead:
            evidence = chase_observation(row)
            if evidence is not None:
                observations.append(evidence)
    if len(observations) < 8:
        return reject('Insufficient chase evidence')
    hypotheses = Counter(((x['team'], x['derived_target']) for x in observations))
    (team, target), support = hypotheses.most_common(1)[0]
    if support / len(observations) < 0.9:
        return reject('Conflicting chase targets')
    if team == previous_team:
        return reject('Batting-team change not supported')
    if target - (pr + 1) not in (0, 1):
        return reject('Target inconsistent with previous total')
    matching = sorted([x for x in observations if x['team'] == team and x['derived_target'] == target], key=lambda x: x['timestamp'])
    early = [x for x in matching if x['timestamp'] <= t + 10 and x['runs'] == r and (x['wickets'] == w)]
    if len(early) < 3:
        return reject('No repeated early chase evidence')
    distinct_runs = len({x['runs'] for x in matching})
    if distinct_runs < 3:
        return reject('Insufficient distinct score states')
    if matching[-1]['timestamp'] - matching[0]['timestamp'] < 5:
        return reject('Chase evidence not persistent')
    if any((x['balls_remaining'] > y['balls_remaining'] for y, x in zip(matching, matching[1:]))):
        return reject('Inconsistent remaining-ball progression')
    explicit = []
    for row in records:
        ts = float(row['timestamp'])
        if t <= ts <= t + lookahead:
            value = _target(tokens(row))
            if value is not None:
                explicit.append(value)
    explicit_support = explicit.count(target)
    if explicit_support < 2:
        return reject('No repeated explicit target')
    if explicit_support / len(explicit) < 0.9:
        return reject('Conflicting explicit targets')
    if any((int(state['runs']) == pr and int(state['wickets']) == pw for state in future)):
        return reject('Previous score returned')
    audit.append({'timestamp': t, 'accepted': True, 'previous_team': previous_team, 'new_team': team, 'previous_stable_runs': pr, 'derived_target': target, 'unobserved_run_gap': target - (pr + 1), 'chase_support': support, 'distinct_run_states': distinct_runs, 'early_support': len(early), 'explicit_target_support': explicit_support, 'reason': 'Consistent chase and batting-team change'})
    return True
