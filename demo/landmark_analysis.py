"""Compact numerical evidence and consistency checks for text-only teaching."""
import json
import numpy as np

from demo.comparison import specifications, instruction
from demo.teaching_evidence import _metric, _wrist, FEATURE_COMPONENT, STATES
from demo.visual_review import educator_instruction, identity
from demo.temporal import frame_series, events, phase_roles, segments
from demo.feedback_contract import CONTRACT, resolve_finding, normalize_primary, reason_code, remove_conflicts, group_adjustments, window_for
from demo.finger_motion import build_motion_evidence
from demo.assessment_consistency import direction_check, direction_evidence

VERSION = 'landmark_text_v7'


def numbers(value):
    if value is None:
        return None
    return [round(float(v), 3) if np.isfinite(v) else None for v in np.asarray(value).reshape(-1)]


def metric(frame, aspect, spec):
    if spec['feature'] in ('movement_extent', 'movement_direction'):
        return _wrist(frame, aspect, spec['hand'])
    return _metric(frame, aspect, {**spec, 'expected_state': 'right' if spec.get('axis') == 'x' else 'higher'})


def build_evidence(raw, aspect, numerical, hands):
    aligned = numerical['aligned_reference_lookup']; stamps = np.asarray(numerical['timestamps'])
    ids = sorted(aligned)
    if len(ids) < 2: raise ValueError('Aligned reference measurements are unavailable.')
    specs = list(specifications(hands))
    specs += [{'feature':'finger_coordination','hand':h,'finger':'thumb','related_finger':f}
              for h in hands for f in ('index','middle','ring','pinky')]
    rows, lookup, summaries, dense, sources = [], {}, [], [], {}
    windows = []
    groups = list(np.array_split(ids, min(8,len(ids))))
    for k,g in enumerate(groups):
        windows.append({'id':k,'frames':[int(g[0]),int(g[-1])],
            'seconds':[float(stamps[g[0]]),float(stamps[g[-1]])],
            'phase':'beginning' if k/len(groups)<.375 else 'middle' if k/len(groups)<.75 else 'end', 'phase_certainty':'limited'})
    for i in ids:
        for ref in aligned.get(i,[]):
            signer = ref.get('signer')
            if not signer: continue
            source = sources.setdefault(signer,{'record':ref.get('record'),'frames':{},'mapping':{}})
            source['frames'][i]=ref['raw'];source['aspect']=ref['aspect']
            source['mapping'][i]=ref.get('local_frame',i)
    sample_ids = np.unique(np.rint(np.linspace(ids[0],ids[-1],32)).astype(int))
    for source in sources.values():
        record=source['record']
        source['roles']=phase_roles(record['raw'],source['aspect'],hands) if record is not None else []
    for window,group in zip(windows,groups):
        votes=[]
        for source in sources.values():
            labels=[source['roles'][source['mapping'][int(i)]] for i in group if int(i) in source['mapping'] and source['roles']]
            if labels:
                label=max(set(labels),key=labels.count)
                if label!='unclear' and labels.count(label)/len(labels)>=.75: votes.append(label)
        if len(votes)>=2:
            label=max(set(votes),key=votes.count)
            if votes.count(label)/len(votes)>=.75:
                window['role']=label; window['phase_certainty']='reference_consensus'
    temporal_local = {}
    def aggregate(values, feature):
        good=np.isfinite(values).all(axis=1)
        if not good.any(): return None
        if feature in ('movement_extent','movement_direction'):
            if not good.all() or len(values)<2: return None
            return np.array([np.linalg.norm(np.diff(values,axis=0),axis=1).sum()]) if feature=='movement_extent' else values[-1]-values[0]
        return np.median(values[good],axis=0)
    for spec_id,spec in enumerate(specs):
        original, actual = frame_series(raw,aspect,spec,stamps)
        refs, ref_events, ref_traces = {}, {}, {}
        for signer,source in sources.items():
            record=source['record']
            if record is not None:
                rraw=record['raw']; rt=np.arange(len(rraw))/float(record['row'].get('output_fps') or 30)
            else:
                rraw=np.asarray([source['frames'].get(i,np.zeros_like(raw[0])) for i in range(len(raw))]);rt=stamps
            _, rseries=frame_series(rraw,source['aspect'],spec,rt)
            matched=np.full_like(actual,np.nan)
            for i,j in source['mapping'].items():
                if 0<=j<len(rseries): matched[i]=rseries[j]
            refs[signer]=matched
            if spec['feature']=='finger_coordination': ref_events[signer]=events(rseries[:,0],rt)
            ref_traces[signer]=[numbers(matched[i]) for i in sample_ids]
        pool=np.asarray(list(refs.values()))
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            centre=np.nanmedian(pool,axis=0) if len(pool) else np.full_like(actual,np.nan)
            low=np.nanmin(pool,axis=0) if len(pool) else centre.copy()
            high=np.nanmax(pool,axis=0) if len(pool) else centre.copy()
            variation=np.nanmedian(abs(pool-centre),axis=0) if len(pool) else centre.copy()
        floors=np.array([.1,.1,10,10,10,10]) if spec['feature']=='finger_extension' else .1
        delta=actual-centre
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            magnitude=np.nanmedian(abs(delta)/np.maximum(variation*1.4826,floors),axis=1)
        good=np.isfinite(actual).all(axis=1)&np.isfinite(centre).all(axis=1)
        reliable=good[ids]
        signing_ids=[int(i) for w,g in zip(windows,groups) if w.get('role')=='signing' for i in g]
        ranking_ids=signing_ids or ids
        ranking_good=good[ranking_ids]
        score=float(np.nanmedian(magnitude[ranking_ids][ranking_good])) if ranking_good.any() else 0.
        direction=numbers(np.nanmedian(delta[ids][reliable],axis=0)) if reliable.any() else None
        summary={'specification':spec_id,'strength':round(score,3),'coverage':round(float(reliable.mean()),3),
            'signed_difference':direction,'frames': [ids[0],ids[-1]], 'evidence_ids':[],
            'persistent_fraction':round(float(np.mean(magnitude[ids][reliable]>1)),3) if reliable.any() else 0.,
            'ranking_context':'signing' if signing_ids else 'phase_uncertain'}
        if spec['feature']=='finger_coordination':
            summary['learner_events']=events(original[ids,0],stamps[ids])
            summary['reference_events']=ref_events
        for bin_id,group in enumerate(groups):
            a=aggregate(actual[group],spec['feature'])
            values={s:v for s,r in refs.items() if (v:=aggregate(r[group],spec['feature'])) is not None}
            p=np.asarray(list(values.values()));mid=np.median(p,axis=0) if len(p) else None
            lo=p.min(axis=0) if len(p) else None;hi=p.max(axis=0) if len(p) else None
            eid=len(rows);coverage=float(np.isfinite(actual[group]).all(axis=1).mean())
            row=[eid,spec_id,bin_id,numbers(a),numbers(mid),numbers(lo),numbers(hi),numbers(a-mid) if a is not None and mid is not None else None,round(coverage,3),len(values)]
            rows.append(row);summary['evidence_ids'].append(eid)
            lookup[eid]={'spec':spec,'window':windows[bin_id]['frames'],'actual':row[3],
                'reference_median':row[4],'coverage':row[8],'signers':row[9]}
        temporal_local[spec_id]={'original':original,'smoothed':actual,'references':refs,'difference':delta}
        summaries.append(summary)
        dense.append({'specification':spec_id,'learner':[numbers(actual[i]) for i in sample_ids],
            'reference_median':[numbers(centre[i]) for i in sample_ids],
            'reference_low':[numbers(low[i]) for i in sample_ids],'reference_high':[numbers(high[i]) for i in sample_ids],
            'signers':ref_traces})
    summaries.sort(key=lambda s:(s['strength']*s['coverage'],s['persistent_fraction']),reverse=True)
    priority={s['specification']:i for i,s in enumerate(summaries)}
    dense.sort(key=lambda d:priority[d['specification']])
    payload={'version':VERSION,'specifications':specs,'windows':windows,
        'citation_contract':CONTRACT,
        'component_labels':{str(i):'/'.join(str(s.get(k,'')) for k in ('hand','feature','finger','related_finger','axis')).rstrip('/') for i,s in enumerate(specs)},
        'units':{'finger_extension':['tip_wrist/palm','tip_mcp/palm','mean_pip_dip_deg','base_deg','pip_deg','dip_deg'],
                 'thumb_joints':['cmc','mcp','ip'],'finger_coordination':'thumb_partner_gap/palm; events in original seconds',
                 'position':'shoulder widths; x right, y down'},
        'columns':['id','specification','window','learner','reference_median','reference_low','reference_high','delta','coverage','signers'],
        'rows':rows,'ranked_temporal_evidence':summaries,
        'phase_grid':{'frames':sample_ids.tolist(),'seconds':[round(float(stamps[i]),3) for i in sample_ids]},
        'traces':dense,'ranges_are_advisory':True,'missing_is_unknown':True,
        'alignment':{'method':numerical.get('alignment_method','provided_alignment'),
            'source_frames':{s:[[i,j] for i,j in src['mapping'].items()] for s,src in sources.items()}},
        'omitted_dense_traces':[]}
    comparisons=[]
    for hand in hands:
        pairs=[s for s in summaries if specs[s['specification']]['feature']=='finger_coordination' and specs[s['specification']]['hand']==hand]
        def activity(event): return sum(e['excursion'] for e in event.get('events',[]))
        ref_strength={specs[s['specification']]['related_finger']:float(np.median([activity(e) for e in s['reference_events'].values()])) if s['reference_events'] else 0. for s in pairs}
        actual_strength={specs[s['specification']]['related_finger']:activity(s['learner_events']) for s in pairs}
        comparisons.append({'hand':hand,'reference_action_excursion_by_partner':ref_strength,
            'learner_action_excursion_by_partner':actual_strength,
            'interpretation':'gap travel only; no active-partner label is inferred',
            'not_a_diagnosis':True})
    payload['coordination_comparisons']=comparisons
    motion=build_motion_evidence(raw,aspect,stamps,hands,sources,windows)
    motion_local=motion.pop('_local')
    payload.update(motion)
    payload.update(direction_evidence(specs,lookup,windows))
    # Preserve every original-time event while removing repeated JSON keys.
    payload['event_columns']=['kind','start_seconds','end_seconds','excursion_palm_lengths']
    payload['reference_event_columns']=['opening_count','closing_count','noise_mad','threshold','coverage','minimum','maximum','events']
    def compact_events(event):
        return {**event,'events':[[e['kind'],round(e['start'],3),round(e['end'],3),e['excursion']] for e in event['events']]}
    for summary in summaries:
        if 'learner_events' in summary:
            temporal_local[summary['specification']]['events']={'learner':summary['learner_events'],'references':summary['reference_events']}
            summary['learner_events']=compact_events(summary['learner_events'])
            summary['reference_events']={s:[compact_events(e)[k] for k in payload['reference_event_columns']] for s,e in summary['reference_events'].items()}
    # Preserve full local evidence; the transport builds a separately audited,
    # bounded representation for the model without discarding any component.
    payload['input_limit_policy']='full_local_evidence_bounded_transmission'
    payload['citation_window_count']=len(groups)
    return {'payload':payload,'lookup':lookup,'timestamps':stamps.tolist(),
            'temporal_local':temporal_local,'motion_local':motion_local}


def checked_instruction(finding,evidence,ids):
    import re
    text=str(finding.get('instruction','')).strip()
    clauses=finding.get('instruction_clauses')
    notes=[]
    def partner_words(sentence):
        words=set(re.findall('[a-z]+',sentence.lower()))
        if 'little' in words: words.add('pinky')
        return words

    def checked_coordination(sentence, complete=True):
        words=partner_words(sentence)
        intended=finding['related_finger']; observed=finding['observed_finger']
        if not {'thumb',intended}<=words or (complete and observed not in words):
            return False
        if words & ({'index','middle','ring','pinky'}-{intended,observed}):
            return False
        # A contrast must say which partner to use and which to stop using.
        parts=re.split(r'\binstead of\b|\brather than\b|,\s*not\b',sentence.lower(),maxsplit=1)
        if len(parts)==2:
            before=partner_words(parts[0]); after=partner_words(parts[1])
            return intended in before and observed in after and observed not in before and intended not in after
        return observed not in words or not complete
    def checked_primary(sentence):
        # Text mode retains model prose or withholds the primary action. It
        # must not silently substitute a local template for rejected advice.
        named_words=set(re.findall('[a-z]+',sentence.lower()))
        if 'little' in named_words: named_words.add('pinky')
        if finding.get('finger') and finding['finger'] not in named_words:
            return ''
        if finding['feature']=='movement_direction' or (finding['feature']=='hand_location' and finding['expected_state'] in ('left','right')):
            words=set(re.findall('[a-z]+',sentence.lower()))
            direction_words=set(re.findall('[a-z]+',re.sub(r'\b(?:left|right)\s+(?:hand|arm)\b','hand',sentence.lower())))
            direction=finding['expected_state']
            actions={'up':{'up','upward','upwards'},'down':{'down','downward','downwards'},
                'left':{'left','leftward'},'right':{'right','rightward'},'reference_direction':{'follow','trace'}}
            if finding['hand'] in words and direction_words&actions[direction] and not re.search(r'reference|landmark|prompt',sentence,re.I):
                return sentence
            return ''
        # Joint location words are not finger names. Validate ordinary verb
        # forms without replacing the educator's displayed prose.
        lexical=re.sub(r'\bmiddle\s+(joints?|knuckles?)\b',r'intermediate \1',sentence,flags=re.I)
        # A negated opposite action describes the desired posture, not an
        # instruction to perform that opposite action. Keep the original
        # teacher wording for display; normalize only the validation copy.
        if finding['expected_state']=='extended':
            lexical=re.sub(r'\b(?:do|does|should|must)\s+not\s+(?:fold|bend|curl|tuck)\b',
                'remain extended',lexical,flags=re.I)
        elif finding['expected_state']=='curled':
            lexical=re.sub(r'\b(?:do|does|should|must)\s+not\s+(?:extend|straighten)\b',
                'remain curled',lexical,flags=re.I)
        forms={r'\b(?:extending|extended|extends|extension)\b':'extend',
            r'\b(?:straight|straighter|straightening|straightened|straightens)\b':'straighten',
            r'\b(?:curling|curled|curls)\b':'curl',r'\b(?:bending|bent|bends)\b':'bend',
            r'\b(?:folding|folds|tuck|tucked|tucking|tucks)\b':'fold'}
        for pattern,replacement in forms.items(): lexical=re.sub(pattern,replacement,lexical,flags=re.I)
        checked=educator_instruction({**finding,'instruction':lexical})
        return sentence if checked==lexical else ''
    if not isinstance(clauses,list) or not clauses:
        if finding['feature']=='finger_coordination':
            complete,normalization=normalize_primary(text,finding)
            return (complete,normalization+['Instruction source: complete Qwen instruction.']) if complete and checked_coordination(complete) else ('', ['Complete instruction does not identify the intended and observed thumb partners in the correct roles.'])
        # Backward compatibility: only the named primary action survives.
        chunks=re.split(r'[,;]|\b(?:while|keeping|ensuring|so that|to match)\b',text,flags=re.I)
        text=chunks[0].strip().rstrip('.')+'.'
        if len(chunks)>1: notes.append('Removed an additional clause without separate evidence.')
        if re.search(r'\b(other|rest|remaining|all)\b',text,re.I):
            return '', ['Primary instruction makes an unsupported group claim.']
        text,normalization=normalize_primary(text,finding)
        notes+=normalization
        if not text: return '',notes
        base=checked_primary(text)
        return base,notes
    retained=[]
    full,full_notes=normalize_primary(text,finding)
    notes+=full_notes
    # The complete Qwen instruction is the learner-facing action. A shorter
    # primary clause supplies citations but need not repeat the observed partner.
    if finding['feature']=='finger_coordination' and (not full or not checked_coordination(full)):
        return '', ['Complete instruction does not identify the intended and observed thumb partners in the correct roles.']
    for index,clause in enumerate(clauses[:4]):
        if not isinstance(clause,dict): continue
        sentence=str(clause.get('text','')).strip()
        if index==0:
            sentence,normalization=normalize_primary(sentence,finding)
            notes+=normalization
        cited=clause.get('evidence_ids',[]);targets=clause.get('targets',[])
        valid=bool(sentence) and len(sentence)<=240 and isinstance(cited,list) and bool(cited) and all(type(i) is int and i in evidence['lookup'] for i in cited)
        if index==0:
            valid=valid and bool(set(cited)&set(ids))
            valid=valid and not re.search(r'\b(other|rest|remaining|all)\b',sentence,re.I)
            if finding['feature']=='finger_coordination':
                valid=valid and checked_coordination(sentence,complete=False)
        else:
            valid=valid and isinstance(targets,list) and bool(targets)
            named=set(re.findall('[a-z]+',sentence.lower()))&{'thumb','index','middle','ring','pinky','little'}
            declared={t.get('finger') for t in targets if isinstance(t,dict)}
            hands={t.get('hand') for t in targets if isinstance(t,dict)}
            named_hands=set(re.findall('[a-z]+',sentence.lower()))&{'left','right'}
            valid=valid and hands<={'left','right'} and named_hands<=hands
            if 'pinky' in declared: declared.add('little')
            valid=valid and named<=declared
            if re.search(r'\b(other|rest|remaining|all)\b',sentence,re.I):
                required={'thumb','index','middle','ring','pinky'}
                if not re.search(r'\ball\b',sentence,re.I):
                    required -= {finding.get('finger'),finding.get('related_finger'),finding.get('observed_finger')}
                valid=valid and required<=declared
            # Extra state requirements need reference joint evidence, not the primary finger citation.
            for target in targets:
                if not isinstance(target,dict) or target.get('state') not in ('curled','extended'): valid=False;continue
                matching=[evidence['lookup'][i] for i in cited if i in evidence['lookup'] and
                    evidence['lookup'][i]['spec']['feature']=='finger_extension' and
                    evidence['lookup'][i]['spec']['hand']==target.get('hand') and
                    evidence['lookup'][i]['spec']['finger']==target.get('finger') and
                    evidence['lookup'][i]['coverage']>=.5 and evidence['lookup'][i]['signers']>=1 and
                    any(evidence['lookup'][i]['window'][0]<=evidence['lookup'][j]['window'][1] and
                        evidence['lookup'][j]['window'][0]<=evidence['lookup'][i]['window'][1] for j in ids)]
                refs=[m['reference_median'] for m in matching if m.get('reference_median') and len(m['reference_median'])>=6]
                if not refs: valid=False;continue
                angles=np.asarray(refs)[:,3:6]
                state='extended' if np.all(np.median(angles,axis=0)>=155) else 'curled' if np.any(np.median(angles,axis=0)<=135) else 'unclear'
                valid=valid and state==target['state']
        if re.search(r'\b(press|touch|pressure|tightly|depth|rotation)\b',sentence,re.I): valid=False
        if valid: retained.append(sentence)
        elif index==0: return '', ['Primary clause failed evidence consistency.']
        else: notes.append('Removed unsupported additional clause: '+sentence)
    combined=' '.join(retained)
    if finding['feature']=='finger_coordination' and retained:
        if retained[0]!=full: notes.append('Used the complete instruction; the cited primary clause was abbreviated.')
        notes.append('Instruction source: complete Qwen instruction.')
        combined=' '.join([full,*retained[1:]])
    # Primary action/anatomy still uses the existing safe wording check.
    if finding['feature']!='finger_coordination' and retained:
        primary=checked_primary(retained[0])
        if not primary: return '', ['Primary action contradicts its structured adjustment or anatomy.']
        combined=' '.join([primary,*retained[1:]])
    return combined[:240],notes


def interpret_findings(result, evidence):
    """Check citations and internal consistency, without a reference-range veto."""
    accepted, details = [], []
    for proposal_index,proposed in enumerate(result.get('findings', [])):
        finding = dict(proposed) if isinstance(proposed, dict) else {}
        detail = {**finding, 'proposal_index':proposal_index,'status': 'not_established', 'source': 'qwen_text'}
        try:
            feature, hand = finding.get('feature'), finding.get('hand')
            if feature not in {**FEATURE_COMPONENT, 'finger_coordination': 'finger_configuration'} or hand not in ('left','right'):
                raise ValueError('Invalid component or hand.')
            observed, expected = finding.get('observed_state'), finding.get('expected_state')
            if feature=='finger_coordination':
                intended=finding.get('related_finger');actual=finding.get('observed_finger')
                if intended and intended==actual:
                    raise ValueError(f'No substitution is specified: intended and observed partners are both {intended}.')
                if intended not in ('index','middle','ring','pinky') or actual not in ('index','middle','ring','pinky'):
                    raise ValueError('Qwen did not name distinct intended and observed partner fingers; no replacement action can be displayed.')
                if finding.get('finger')!='thumb' or (observed,expected)!=('wrong_partner','use_reference_partner'):
                    raise ValueError('Coordination anatomy or adjustment is inconsistent.')
            if feature in STATES and (observed, expected) not in STATES[feature]:
                raise ValueError('Observation and adjustment disagree.')
            if feature == 'movement_direction' and (expected not in ('up','down','left','right','reference_direction') or observed not in ('different','reversed','up','down','left','right')):
                raise ValueError('Invalid direction.')
            finding,resolution=resolve_finding(finding,evidence)
            detail['evidence_resolution']=resolution
            ids = finding.get('evidence_ids', [])
            if not isinstance(ids, list) or not ids or not all(type(i) is int and i in evidence['lookup'] for i in ids):
                raise ValueError('Unknown evidence IDs.')
            moments = [evidence['lookup'][i] for i in ids]
            for moment in moments:
                spec = moment['spec']
                anatomy_keys=('feature','hand','finger') if feature=='finger_coordination' else ('feature','hand','finger','related_finger')
                if any(finding.get(k, '') != spec.get(k, '') for k in anatomy_keys) or (feature=='finger_coordination' and spec.get('related_finger') not in (finding['related_finger'],finding['observed_finger'])):
                    raise ValueError('Cited anatomy does not match finding.')
                if feature == 'hand_location' and (expected in ('left','right')) != (spec.get('axis') == 'x'):
                    raise ValueError('Cited axis does not match adjustment.')
            # A weak citation cannot invalidate independently usable intervals.
            # Anatomy/unknown-ID errors above still reject the finding outright.
            discarded = [i for i in ids if not evidence['lookup'][i]['actual']
                         or not evidence['lookup'][i]['reference_median']
                         or evidence['lookup'][i]['coverage'] < .5
                         or evidence['lookup'][i]['signers'] < 1]
            ids = [i for i in ids if i not in discarded]
            if not ids:
                raise ValueError('Relevant measurements are unavailable or insufficiently tracked.')
            moments = [evidence['lookup'][i] for i in ids]
            if feature=='finger_coordination' and {m['spec']['related_finger'] for m in moments}!={finding['related_finger'],finding['observed_finger']}:
                raise ValueError('Coordination requires usable evidence for both thumb partners.')
            finding['evidence_ids'] = ids
            finding['evidence_windows_resolved']=sorted({window_for(evidence,m) for m in moments})
            detail['discarded_evidence_ids'] = discarded
            detail['usable_evidence_ids'] = ids
            for claim in finding.get('claims', []):
                if isinstance(claim,dict) and claim.get('scope')=='clip_action_excursion':
                    # Scope resolution is based on the existing named-pair
                    # summary, not on trusting a model-supplied replacement.
                    if claim.get('evidence_id') not in ids or '_resolved_value' not in claim or not np.isfinite(float(claim['value'])) or abs(float(claim['value'])-claim['_resolved_value'])>.002:
                        raise ValueError('Clip movement claim does not match its coordination summary.')
                    continue
                if isinstance(claim, dict) and claim.get('evidence_id') in discarded:
                    # Do not silently retain advice justified by a discarded numerical claim.
                    raise ValueError('A numerical claim depends on an insufficiently tracked interval.')
                if not isinstance(claim, dict) or claim.get('evidence_id') not in ids:
                    raise ValueError('Numerical claims must cite the finding evidence.')
                row = evidence['lookup'].get(claim.get('evidence_id'))
                channel = claim.get('channel')
                field = claim.get('field')
                if row is None or field not in ('actual','reference_median') or type(channel) is not int or channel < 0:
                    raise ValueError('Invalid numerical claim.')
                if not np.isfinite(float(claim['value'])) or abs(float(claim['value']) - row[field][channel]) > .002:
                    raise ValueError('Numerical claim does not match supplied evidence.')
            for claim in finding.get('comparisons',[]):
                if not isinstance(claim,dict) or claim.get('evidence_id') not in ids:
                    raise ValueError('Comparison must cite usable finding evidence.')
                row=evidence['lookup'][claim['evidence_id']]; ch=claim.get('channel')
                if type(ch) is not int or ch<0: raise ValueError('Invalid comparison channel.')
                delta=row['actual'][ch]-row['reference_median'][ch]
                if claim.get('relation') not in ('higher','lower') or (claim['relation']=='higher' and delta<=0) or (claim['relation']=='lower' and delta>=0):
                    raise ValueError('Numerical comparison reverses the supplied values.')
            import re
            prose=' '.join(str(finding.get(k,'')) for k in ('difference','instruction'))
            if re.search(r'\b(?:higher|lower|larger|smaller)\s+angles?\b|\bangles?\s+(?:is|are|remains?)?\s*(?:higher|lower|larger|smaller)\b',prose,re.I) and not finding.get('comparisons'):
                raise ValueError('An angle comparison requires a checked numerical comparison.')
            directional=direction_check(finding,moments,evidence['payload']['windows'])
            if directional:
                detail['direction_check']=directional
                if directional['status']!='supported':
                    raise ValueError(directional['reason'])
            ordered = sorted(ids, key=lambda i: evidence['lookup'][i]['window'][0])
            runs = []
            for eid in ordered:
                if not runs or evidence['lookup'][eid]['window'][0] > evidence['lookup'][runs[-1][-1]]['window'][1] + 1:
                    runs.append([eid])
                else:
                    runs[-1].append(eid)
            replay_ids = max(runs, key=lambda run: evidence['lookup'][run[-1]]['window'][1] - evidence['lookup'][run[0]]['window'][0])
            frames = [evidence['lookup'][replay_ids[0]]['window'][0], evidence['lookup'][replay_ids[-1]]['window'][1]]
            # Refine the citation interval using full-resolution tracks, never
            # joining missing tracking across a coarse citation window.
            temporal=evidence.get('temporal_local',{})
            if temporal:
                specs=evidence['payload']['specifications']
                spec_ids=[i for i,s in enumerate(specs) if s['feature']==feature and s['hand']==hand and s.get('finger','')==finding.get('finger','') and
                    (s.get('related_finger','') in (finding.get('related_finger',''),finding.get('observed_finger','')) if feature=='finger_coordination' else s.get('related_finger','')==finding.get('related_finger','')) and
                    (feature!='hand_location' or s.get('axis')==moments[0]['spec'].get('axis'))]
                valid=np.ones(len(evidence['timestamps']),dtype=bool)
                for sid in spec_ids:
                    track=temporal[sid]
                    valid &= np.isfinite(track['smoothed']).all(axis=1)
                    valid &= np.any([np.isfinite(r).all(axis=1) for r in track['references'].values()],axis=0)
                inside=np.zeros_like(valid)
                for eid in replay_ids:
                    a,b=evidence['lookup'][eid]['window'];inside[a:b+1]=True
                runs_full=segments(np.where((valid&inside)[:,None],0.,np.nan),np.asarray(evidence['timestamps']))
                if not runs_full: raise ValueError('No contiguous tracked replay interval.')
                run=max(runs_full,key=lambda r:evidence['timestamps'][r[-1]]-evidence['timestamps'][r[0]])
                frames=[run[0],run[-1]]
            detail['replay_evidence_ids'] = replay_ids
            if frames[1] <= frames[0]:
                raise ValueError('An interval is required.')
            finding.update(component=FEATURE_COMPONENT.get(feature,'finger_configuration'), learner_frame_ids=frames,
                proposal_index=proposal_index,
                reference_frame_ids=[0], confidence=.9, assessable=True,
                difference=str(finding.get('difference') or 'A difference was identified in the supplied measurements.')[:240],
                verification_status='model_assessment', source='qwen_text', id=identity(finding)+('.'+finding.get('observed_finger','') if feature=='finger_coordination' else ''))
            ranks=evidence['payload'].get('ranked_temporal_evidence',[])
            finding['evidence_strength']=max((r['strength']*r['coverage']*r['persistent_fraction'] for r in ranks if set(ids)&set(r['evidence_ids'])),default=0.)
            finding['instruction'], clause_notes = checked_instruction(finding,evidence,ids)
            detail['instruction_checks'] = clause_notes
            detail['instruction_contract'] = 'complete_instruction_v1'
            if not finding['instruction']:
                raise ValueError(clause_notes[0] if clause_notes else 'The primary instruction contradicts its stated action or anatomy.')
            duplicate=next((f for f in accepted if f.get('base_id',f['id'])==finding['id'] and
                f['instruction']==finding['instruction'] and f['learner_frame_ids']==finding['learner_frame_ids']),None)
            finding['base_id']=finding['id']
            if duplicate is not None:
                finding['id']=duplicate['id']
            if duplicate is None and any(f['id']==finding['id'] for f in accepted):
                finding['id']+=f'.proposal{proposal_index}'
            if duplicate is None: accepted.append(finding)
            detail.update(status='model_assessment',accepted_id=finding['id'],resolved_evidence_ids=ids,
                displayed_instruction=finding['instruction'],summary='Qwen landmark assessment; basic consistency checks passed. Not independently verified.')
            if duplicate is not None:
                detail.update(status='duplicate',grouped_into=duplicate['id'],summary='Duplicate validated adjustment; retained with the existing correction.')
            if discarded:
                detail['summary'] += f' Ignored {len(discarded)} insufficiently tracked citation(s); retained {len(ids)} usable citation(s).'
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            detail.update(reason=str(exc),error_code=reason_code(str(exc)))
        details.append(detail)
    compatible=remove_conflicts(accepted,details)
    return group_adjustments(compatible,details), details
