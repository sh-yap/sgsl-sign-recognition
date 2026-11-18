"""Bounded model input; full-resolution evidence stays in the assessment cache."""
import copy


REQUEST_LIMIT_BYTES = 65536
OUTPUT_LIMIT_TOKENS = 4096


def compact_evidence(payload, samples=16):
    if payload.get('transmission',{}).get('mode')=='bounded_temporal_v1':
        return payload
    if 'rows' not in payload or 'specifications' not in payload:
        return copy.deepcopy(payload)
    packed=copy.deepcopy(payload)
    # Row IDs and precomputed differences duplicate anatomy/window binding and
    # actual/reference values. Keep all components, windows and reference ranges.
    columns=payload['columns']
    keep=[k for k in columns if k not in ('id','delta')]
    positions=[columns.index(k) for k in keep]
    packed['columns']=keep
    packed['rows']=[[row[i] for i in positions] for row in payload['rows']]
    n=len(payload.get('phase_grid',{}).get('frames',[]))
    take=sorted({round(i*(n-1)/(min(samples,n)-1)) for i in range(min(samples,n))}) if n>1 else list(range(n))
    packed['phase_grid']={k:[v[i] for i in take] for k,v in payload.get('phase_grid',{}).items()}
    packed['traces']=[{'specification':t['specification'],
        'learner':[t['learner'][i] for i in take],
        'reference_median':[t['reference_median'][i] for i in take]} for t in payload.get('traces',[])]
    # Thumb-contact and coordination gaps share identical measurements. Encode
    # verified duplicates once, with explicit aliases; retain both components.
    specs=payload['specifications'];aliases={}
    for sid,spec in enumerate(specs):
        if spec['feature']!='thumb_contact': continue
        target=next((j for j,s in enumerate(specs) if s['feature']=='finger_coordination' and
            all(s.get(k)==spec.get(k) for k in ('hand','finger','related_finger'))),None)
        if target is None: continue
        source_rows=[row for row in packed['rows'] if row[0]==sid]
        target_rows=[row for row in packed['rows'] if row[0]==target]
        source_trace=next((t for t in packed['traces'] if t['specification']==sid),None)
        target_trace=next((t for t in packed['traces'] if t['specification']==target),None)
        if source_rows and [r[1:] for r in source_rows]==[r[1:] for r in target_rows] and source_trace and target_trace and all(source_trace[k]==target_trace[k] for k in ('learner','reference_median')):
            aliases[str(sid)]=target
    packed['component_aliases']=aliases
    packed['rows']=[row for row in packed['rows'] if str(row[0]) not in aliases]
    packed['traces']=[t for t in packed['traces'] if str(t['specification']) not in aliases]
    for summary in packed.get('ranked_temporal_evidence',[]):
        summary.pop('evidence_ids',None)
        summary.pop('frames',None)
        if 'reference_events' in summary:
            compact={}
            for signer,value in summary['reference_events'].items():
                event=dict(zip(payload.get('reference_event_columns',[]),value)) if isinstance(value,list) else value
                events=event.get('events',[])
                excursion=sum(e[3] if isinstance(e,list) else e['excursion'] for e in events)
                compact[signer]=[event.get('opening_count'),event.get('closing_count'),event.get('coverage'),
                    event.get('minimum'),event.get('maximum'),round(excursion,3)]
            summary['reference_events']=compact
    ranking_columns=['specification','strength','coverage','persistent_fraction','ranking_context']
    summaries=packed.get('ranked_temporal_evidence',[])
    packed['ranking_columns']=ranking_columns
    packed['coordination_events']={str(s['specification']):{'learner_events':s['learner_events'],
        'reference_events':s['reference_events']} for s in summaries if 'learner_events' in s}
    packed['ranked_temporal_evidence']=[[s.get(k) for k in ranking_columns] for s in summaries]
    # The same labels are already spelled out in specifications.
    packed.pop('component_labels',None)
    packed['reference_event_columns']=['opening_count','closing_count','coverage','minimum','maximum','total_excursion']
    packed['alignment']={'method':payload.get('alignment',{}).get('method')}
    packed.pop('input_limit_policy',None)
    packed['transmission']={'mode':'bounded_temporal_v1','request_limit_bytes':REQUEST_LIMIT_BYTES,
        'output_limit_tokens':OUTPUT_LIMIT_TOKENS,'trace_samples':len(take),
        'all_components_retained':True,'all_windows_and_ranges_retained':True,
        'learner_original_time_events_retained':True,
        'omitted_repeated_detail':['per_signer_dense_traces','per_signer_event_timestamps',
            'dense_reference_bounds_already_in_window_ranges','full_alignment_frame_map','duplicate_row_ids_deltas_and_labels','identical_gap_components_encoded_with_aliases'],
        'full_evidence_retained_in_export':True}
    return packed
