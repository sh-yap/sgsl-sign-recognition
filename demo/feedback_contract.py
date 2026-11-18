"""Resolve teaching feedback to anatomy and time, independently of model row IDs."""
import copy
import re
import math


CONTRACT = 'component_windows_v1'


def matches(spec, finding, partner=None):
    if any(spec.get(k, '') != finding.get(k, '') for k in ('feature', 'hand', 'finger')):
        return False
    if finding['feature'] == 'finger_coordination':
        return spec.get('related_finger') in ({partner} if partner else {finding.get('related_finger'), finding.get('observed_finger')})
    if spec.get('related_finger', '') != finding.get('related_finger', ''):
        return False
    return finding['feature'] != 'hand_location' or spec.get('axis') == ('x' if finding.get('expected_state') in ('left', 'right') else 'y')


def window_for(evidence, row):
    return next(w['id'] for w in evidence['payload']['windows'] if w['frames'] == row['window'])


def resolve_rows(finding, windows, evidence, partner=None):
    available={w['id'] for w in evidence['payload']['windows']}
    if not isinstance(windows,list) or not windows or not all(type(w) is int and w in available for w in windows):
        raise ValueError('Unknown or missing evidence windows.')
    ids=[i for i,row in evidence['lookup'].items() if matches(row['spec'],finding,partner) and window_for(evidence,row) in windows]
    if not ids:
        raise ValueError('No measurements match the named anatomy and windows.')
    return ids


def resolve_finding(proposed, evidence):
    """New responses cite windows; legacy responses can retain matching evidence.

    Cross-component numerical claims are never silently redirected. A legacy
    coordination finding can recover the missing pair only when the existing
    local motion summary agrees with its intended AND observed partners.
    """
    finding=copy.deepcopy(proposed)
    notes=[]
    if 'evidence_windows' in finding:
        ids=resolve_rows(finding,finding['evidence_windows'],evidence)
        notes.append('Resolved the named anatomy and windows to existing aligned measurements.')
    else:
        old=finding.get('evidence_ids',[])
        if not isinstance(old,list) or not old or not all(type(i) is int and i in evidence['lookup'] for i in old):
            raise ValueError('Unknown evidence IDs.')
        ids=[i for i in old if matches(evidence['lookup'][i]['spec'],finding)]
        if not ids:
            raise ValueError('Cited anatomy does not match finding.')
        wrong=[i for i in old if i not in ids]
        if wrong:
            notes.append('Ignored unrelated legacy citation(s): '+', '.join(map(str,wrong))+'.')
        if finding['feature']=='finger_coordination':
            context=next((c for c in evidence['payload'].get('coordination_comparisons',[]) if c['hand']==finding['hand']),{})
            if context.get('reference_most_active_partner')==finding.get('related_finger') and context.get('learner_most_active_partner')==finding.get('observed_finger'):
                windows=sorted({window_for(evidence,evidence['lookup'][i]) for i in ids})
                ids=resolve_rows(finding,windows,evidence)
                notes.append('Resolved both thumb partners in the matching windows; the local motion summary agrees.')
                # These claims belong to rejected citations. Drop the auxiliary
                # claims, never reinterpret their numbers as another component.
                for field in ('claims','comparisons'):
                    original=finding.get(field,[])
                    finding[field]=[c for c in original if isinstance(c,dict) and c.get('evidence_id') not in wrong]
                    if len(finding[field])!=len(original):
                        notes.append('Removed an auxiliary numerical claim attached to unrelated legacy evidence.')
                finding['_resolved_legacy_coordination']=True
    finding['evidence_ids']=ids
    for field in ('claims','comparisons'):
        for claim in finding.get(field,[]):
            if not isinstance(claim,dict): raise ValueError('Invalid numerical claim.')
            if 'window' in claim:
                partner=(claim.get('related_finger') or finding.get('related_finger')) if finding['feature']=='finger_coordination' else None
                rows=resolve_rows(finding,[claim['window']],evidence,partner)
                if len(rows)!=1: raise ValueError('Numerical claim must identify one thumb partner.')
                claim['evidence_id']=rows[0]
            if field=='claims' and finding['feature']=='finger_coordination' and claim.get('field') in ('actual','reference_median'):
                context=next((c for c in evidence['payload'].get('coordination_comparisons',[]) if c['hand']==finding['hand']),{})
                partner=claim.get('related_finger') or finding['related_finger']
                key='learner_action_excursion_by_partner' if claim['field']=='actual' else 'reference_action_excursion_by_partner'
                total=context.get(key,{}).get(partner)
                try:
                    quoted=float(claim['value'])
                    row=evidence['lookup'].get(claim.get('evidence_id'),{})
                    channel=claim.get('channel')
                    value=row.get(claim['field'])
                    matches_window=(type(channel) is int and channel>=0 and value is not None and channel<len(value) and abs(quoted-value[channel])<=.002)
                    if total is not None and math.isfinite(quoted) and abs(quoted-total)<=.002 and (claim.get('scope')=='clip_action_excursion' or not matches_window):
                        claim['scope']='clip_action_excursion';claim['_resolved_value']=total
                        notes.append('Resolved the quoted clip movement total from its named coordination summary; it is not a window-distance value.')
                except (ValueError,TypeError,KeyError):
                    pass  # The numerical validator reports malformed claims.
    clauses=finding.get('instruction_clauses')
    if isinstance(clauses,list):
        for index,clause in enumerate(clauses):
            if not isinstance(clause,dict): continue
            if 'evidence_windows' in clause:
                if index==0:
                    clause['evidence_ids']=resolve_rows(finding,clause['evidence_windows'],evidence)
                    if not set(clause['evidence_ids'])<=set(ids):
                        raise ValueError('Primary clause windows are outside the finding evidence.')
                else:
                    rows=[]
                    try:
                        for target in clause.get('targets',[]):
                            spec={'feature':'finger_extension','hand':target['hand'],'finger':target['finger']}
                            rows+=resolve_rows(spec,clause['evidence_windows'],evidence)
                    except (ValueError,TypeError,KeyError):
                        rows=[]  # Additional clauses are checked independently.
                    clause['evidence_ids']=rows
            elif index==0 and finding.get('_resolved_legacy_coordination'):
                clause['evidence_ids']=ids
    return finding,notes


def normalize_primary(text, finding):
    """Repair presentation only; do not change the action or the named finger."""
    notes=[]
    side=finding['hand']
    named=set(re.findall(r'\b(left|right)\s+(?=thumb\b|index\b|middle\b|ring\b|pinky\b|little\b|hand\b|arm\b)',text,re.I))
    if any(h.lower()!=side for h in named) or re.search(r'\bboth\s+(?:hands|arms|thumbs|index|middle|ring|little|pinky|fingers)\b',text,re.I):
        return '',['Primary instruction names a different hand or an unsupported two-hand action.']
    # Remove a comparison phrase, retaining the concrete educator action.
    def comparison_tail(match):
        tail=match.group()
        # Strip presentation, never hide a second action/anatomical requirement
        # or a description contradicting the proposed adjustment.
        if re.search(r'\b(?:thumb|index|middle|ring|pinky|little|other|rest|remaining|all|curl|fold|bend|straighten|extend|raise|lower|keep|maintain|move|press|touch)\b',tail,re.I):
            return tail
        opposite={'extended':r'\b(?:curled|folded|bent)\b',
                  'curled':r'\b(?:straight|straightened|extended)\b'}.get(finding.get('expected_state'))
        return tail if opposite and re.search(opposite,tail,re.I) else ''
    clean=re.sub(r'\s+(?:to match|as (?:shown|seen|demonstrated) in|like)\b(?=[^.;]*\b(?:reference|examples?|demonstration)\b)[^.;]*',comparison_tail,text,flags=re.I)
    if clean!=text: notes.append('Removed reference-shape wording; retained the stated action.')
    plain=re.sub(r'\s+(?:from|at)\s+(?:the\s+)?(?:base\s+knuckle|(?:PIP|DIP|MCP|CMC|IP)\s+joint)\b','',clean,flags=re.I)
    plain=re.sub(r'\s+by\s+extending\s+(?:the\s+)?(?:(?:PIP|DIP|MCP|CMC|IP)\s*(?:and\s*)?)+joints?\b','',plain,flags=re.I)
    if finding.get('expected_state')=='extended':
        plain=re.sub(r'^Open\b','Straighten',plain,flags=re.I)
        plain=re.sub(r'\bMaintain\s+(?:the\s+)?extension\s+of\s+(?:the|your)\s+((?:left|right)\s+(?:thumb|index|middle|ring|pinky|little)(?:\s+finger)?)',r'Keep your \1 straight',plain,flags=re.I)
    if plain!=clean: notes.append('Simplified technical wording without changing the stated adjustment.')
    clean=plain
    if not named:
        clean,count=re.subn(r'\b(?:your|the)\s+(?=(?:thumb|index|middle|ring|pinky|little|hand|arm)\b)',f'your {side} ',clean,count=1,flags=re.I)
        if not count:
            clean,count=re.subn(r'\b(?=thumb\b|index\b|middle\b|ring\b|pinky\b|little\b|hand\b|arm\b)',f'your {side} ',clean,count=1,flags=re.I)
        if count: notes.append(f'Added {side} from this finding\'s measured hand.')
    return clean.strip(),notes


def reason_code(message):
    message=message.lower()
    if 'opposes the measured joint' in message: return 'measurement_contradiction'
    if 'different joints support' in message: return 'measurement_ambiguous'
    if 'consistent curl/straighten' in message: return 'measurement_unclear'
    if 'approach/return' in message: return 'non_signing_interval'
    if 'no substitution is specified' in message or 'did not name distinct' in message: return 'coordination_underspecified'
    if 'contradict the supplied motion' in message:
        return 'measurement_contradiction'
    if 'tracking' in message or 'tracked' in message or 'unavailable' in message:
        return 'tracking_unclear'
    if 'instruction' in message or 'clause' in message:
        return 'instruction_inconsistent'
    if 'claim' in message or 'comparison' in message:
        return 'numerical_claim_invalid'
    return 'evidence_link_invalid'


def remove_conflicts(accepted, details):
    """Keep compatible findings; withhold only advice opposing an active-pair correction."""
    keep=[]
    for finding in accepted:
        conflict=None
        for pair in accepted:
            if pair['feature']!='finger_coordination' or pair is finding or pair['hand']!=finding['hand']:
                continue
            if set(pair['evidence_windows_resolved']) & set(finding['evidence_windows_resolved']):
                if finding['feature']=='thumb_contact' and finding.get('related_finger')==pair['observed_finger'] and finding['expected_state']=='touching':
                    conflict=pair
                elif finding['feature']=='finger_coordination' and finding.get('related_finger')==pair.get('observed_finger') and finding.get('observed_finger')==pair.get('related_finger'):
                    conflict=pair
        if conflict:
            for detail in details:
                if detail.get('accepted_id')==finding['id']:
                    detail.update(status='not_established',error_code='conflicting_findings',
                        reason='This advice conflicts with the thumb-partner correction in the same interval.')
                    detail.pop('summary',None)
        else: keep.append(finding)
    return keep


def group_adjustments(accepted, details):
    """Group already validated related advice; never infer a missing diagnosis."""
    pairs=[f for f in accepted if f['feature']=='finger_coordination']
    grouped=set()
    for pair in sorted(pairs,key=lambda f:f.get('evidence_strength',0),reverse=True):
        pair['supporting_findings']=[]
        for child in accepted:
            if child['id'] in grouped or child['feature']!='finger_extension' or child['hand']!=pair['hand']:
                continue
            compatible=(child['finger']==pair['observed_finger'] and child['expected_state']=='curled') or (
                child['finger']==pair['related_finger'] and child['expected_state']=='extended')
            if not compatible: continue
            start=max(pair['learner_frame_ids'][0],child['learner_frame_ids'][0])
            end=min(pair['learner_frame_ids'][-1],child['learner_frame_ids'][-1])
            if end<=start: continue
            combined=pair['instruction'].rstrip()+' '+child['instruction'].strip()
            if len(combined)>240: continue  # Keep it as a separate accessible correction.
            pair['instruction']=combined
            pair['learner_frame_ids']=[start,end]
            pair['supporting_findings'].append({'id':child['id'],'proposal_index':child['proposal_index'],
                'feature':child['feature'],'finger':child['finger'],'instruction':child['instruction'],
                'evidence_ids':child['evidence_ids']})
            grouped.add(child['id'])
            for detail in details:
                if detail.get('accepted_id')==child['id'] and detail['status']=='model_assessment':
                    detail.update(status='grouped',grouped_into=pair['id'],
                        summary='Validated advice grouped with a related coordination correction in their shared tracked interval.')
    for pair in pairs:
        for detail in details:
            if detail.get('accepted_id')==pair['id'] and detail['status']=='model_assessment':
                detail['displayed_instruction']=pair['instruction']
    # Several individually supported posture findings can be one useful
    # handshape instruction, including mixed curl/straighten actions. Require
    # the same hand and a shared interval; retain each finding in the audit.
    finger_order=('thumb','index','middle','ring','pinky')
    available=[f for f in accepted if f['id'] not in grouped and f['feature']=='finger_extension'
        and f.get('expected_state') in ('extended','curled') and f.get('finger') in finger_order]
    for anchor in available:
        if anchor['id'] in grouped: continue
        members=[anchor]
        start,end=anchor['learner_frame_ids'][0],anchor['learner_frame_ids'][-1]
        for child in available:
            if child is anchor or child['id'] in grouped or child['hand']!=anchor['hand']:
                continue
            if child['finger'] in {item['finger'] for item in members}: continue
            shared_start=max(start,child['learner_frame_ids'][0])
            shared_end=min(end,child['learner_frame_ids'][-1])
            if shared_end<=shared_start: continue
            members.append(child)
            start,end=shared_start,shared_end
        if len(members)<2: continue
        fingers=sorted({m['finger'] for m in members},key=finger_order.index)
        clauses=[]
        for state,verb in (('extended','straighten'),('curled','curl')):
            names=['little' if finger=='pinky' else finger for finger in fingers
                if any(m['finger']==finger and m['expected_state']==state for m in members)]
            if not names: continue
            names_text=names[0] if len(names)==1 else (
                ' and '.join(names) if len(names)==2 else ', '.join(names[:-1])+' and '+names[-1])
            noun='finger' if len(names)==1 else 'fingers'
            ending=' toward your palm' if state=='curled' else ''
            clauses.append(f'{verb} your {anchor["hand"]} {names_text} {noun}{ending}')
        anchor['instruction']=' and '.join(clauses).capitalize()+'.'
        anchor['fingers']=fingers
        anchor['learner_frame_ids']=[start,end]
        anchor['supporting_findings']=[{'id':child['id'],'proposal_index':child['proposal_index'],
            'feature':child['feature'],'finger':child['finger'],'instruction':child['instruction'],
            'evidence_ids':child['evidence_ids']} for child in members[1:]]
        for child in members[1:]:
            grouped.add(child['id'])
            for detail in details:
                if detail.get('accepted_id')==child['id'] and detail['status']=='model_assessment':
                    detail.update(status='grouped',grouped_into=anchor['id'],
                        summary='Validated finger advice grouped in a shared tracked interval.')
        for detail in details:
            if detail.get('accepted_id')==anchor['id'] and detail['status']=='model_assessment':
                detail['displayed_instruction']=anchor['instruction']
    return [f for f in accepted if f['id'] not in grouped]


def finding_rank(finding):
    return (finding.get('verification_status')=='supported',
        finding.get('source')=='qwen_text' and finding['feature']=='finger_coordination',
        finding['component']=='finger_configuration',finding.get('evidence_strength',0),
        finding.get('severity',1),finding.get('duration',0))
