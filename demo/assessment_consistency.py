"""Check adjustment direction, independently of an acceptable-range grade."""
import re
import numpy as np


DIRECTION_MARGIN_DEGREES=8.


def direction_check(finding,moments,windows):
    if finding.get('feature')!='finger_extension': return None
    by_frames={tuple(w['frames']):w for w in windows}
    selected=[m for m in moments if by_frames.get(tuple(m['window']),{}).get('role') not in ('approach','return')]
    if not selected:
        return {'status':'non_signing_interval','reason':'The proposed handshape correction concerns approach/return rather than the signing action.'}
    signing=[m for m in selected if by_frames.get(tuple(m['window']),{}).get('role')=='signing']
    selected=signing or selected
    dims=[3,4,5] if all(len(m['actual'])>=6 and len(m['reference_median'])>=6 for m in selected) else [2]
    names=['base','middle','end'] if len(dims)==3 else ['combined']
    focus=finding.get('joint_focus') or 'whole'
    if focus not in ('whole','base','middle','end'): return {'status':'unclear','reason':'Unknown joint focus.'}
    if focus!='whole' and focus not in names:
        return {'status':'unclear','reason':'This export does not contain the separate joint requested.'}
    desired=1 if finding['expected_state']=='curled' else -1
    checks=[]
    for name,dim in zip(names,dims):
        delta=np.asarray([m['actual'][dim]-m['reference_median'][dim] for m in selected])
        support=float(np.mean(desired*delta>DIRECTION_MARGIN_DEGREES))
        oppose=float(np.mean(desired*delta < -DIRECTION_MARGIN_DEGREES))
        checks.append({'joint':name,'median_delta_degrees':round(float(np.median(delta)),3),
            'supports_fraction':round(support,3),'opposes_fraction':round(oppose,3)})
    focused=[c for c in checks if focus=='whole' or c['joint']==focus]
    supports=any(c['supports_fraction']>=2/3 for c in focused)
    opposes=any(c['opposes_fraction']>=2/3 for c in focused)
    resolved_focus=focus
    # A generic "curl this finger" correction need not fail because the
    # model chose an unclear base joint while the middle/end joint supports it.
    # Never override a contradicted cited joint or a mixed whole-finger result.
    wording=' '.join([str(finding.get('instruction','')),*[
        str(c.get('text','')) for c in finding.get('instruction_clauses',[]) if isinstance(c,dict)]])
    names_joint=bool(re.search(r'\b(?:base knuckle|MCP|CMC|PIP|DIP|middle joint|end joint|tip joint)\b',wording,re.I))
    if focus!='whole' and not supports and not opposes and not names_joint:
        alternatives=[c for c in checks if c['joint']!=focus and c['supports_fraction']>=2/3]
        if alternatives and not any(c['opposes_fraction']>=2/3 for c in checks):
            supports=True
            resolved_focus=alternatives[0]['joint']
    status='mixed' if supports and opposes else 'supported' if supports else 'contradicted' if opposes else 'unclear'
    reason={'mixed':'Different joints support different adjustments; a specific supported joint is required.',
        'contradicted':'The proposed curl/straighten direction opposes the measured joint differences.',
        'unclear':'A consistent curl/straighten direction was not established in the selected interval.',
        'supported':'The direction agrees with measured differences; this is not a correctness grade.'}[status]
    return {'status':status,'reason':reason,'joint_focus':focus,'resolved_joint':resolved_focus,'checks':checks,
        'margin_degrees':DIRECTION_MARGIN_DEGREES,'window_count':len(selected),'range_grade':False}


def direction_evidence(specs,lookup,windows):
    rows=[]
    for sid,spec in enumerate(specs):
        if spec['feature']!='finger_extension': continue
        moments=[m for m in lookup.values() if m['spec'] is spec and m.get('actual') and m.get('reference_median') and m['coverage']>=.5]
        if not moments: continue
        check=direction_check({**spec,'expected_state':'curled'},moments,windows)
        if not check or not check.get('checks'): continue
        signs=[]
        for item in check['checks']:
            signs.append(1 if item['supports_fraction']>=2/3 else -1 if item['opposes_fraction']>=2/3 else 0)
        rows.append([sid,signs,check['status']])
    return {'direction_columns':['specification','joint_relation','status_for_curl_direction'],
        'finger_direction_evidence':rows,
        'direction_policy':{'+1':'learner joint is consistently straighter; curl is the direction toward the reference',
            '-1':'learner joint is consistently more bent; straighten is the direction toward the reference',
            '0':'not consistent beyond the measurement margin','joint_order':['base','middle','end'],
            'margin_degrees':DIRECTION_MARGIN_DEGREES,'not_a_correctness_grade':True}}
