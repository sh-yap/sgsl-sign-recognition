"""Hand-relative finger motion and advisory reference-pattern comparisons."""
import numpy as np

from demo.teaching_evidence import _hand, _metric, FINGERS, JOINTS
from demo.temporal import angle, smooth, segments

PARTNERS=('index','middle','ring','pinky')


def hand_series(raw,aspect,side,times):
    angles=np.full((len(raw),5,3),np.nan)
    tips=np.full_like(angles,np.nan)
    gaps=np.full((len(raw),4),np.nan)
    for i,frame in enumerate(raw):
        palm=_hand(frame,aspect,side,[0,5,9,17])
        basis=None
        if palm is not None:
            xyz,_=palm
            up=xyz[9]-xyz[0];up/=np.linalg.norm(up)
            across=xyz[5]-xyz[17];across-=up*np.dot(across,up)
            if np.linalg.norm(across)>.005:
                across/=np.linalg.norm(across)
                basis=np.stack([across,up,np.cross(across,up)],axis=1)
        for f,joints in enumerate(JOINTS):
            hand=_hand(frame,aspect,side,list(joints))
            metric=_metric(frame,aspect,{'feature':'finger_extension','hand':side,'finger':FINGERS[f]})
            if hand is None or metric is None: continue
            xyz,_=hand;a,b,c,d=xyz[list(joints)]
            angles[i,f]=[angle(xyz[0]-a,b-a),angle(a-b,c-b),angle(b-c,d-c)]
            length=sum(np.linalg.norm(v) for v in (b-a,c-b,d-c))
            if basis is not None and length>.001:
                tips[i,f]=(d-a)@basis/length
        for p,partner in enumerate(PARTNERS):
            value=_metric(frame,aspect,{'feature':'thumb_contact','hand':side,'finger':'thumb','related_finger':partner})
            if value is not None: gaps[i,p]=value[0]
    for f in range(5):
        angles[:,f]=smooth(angles[:,f],times)
        tips[:,f]=smooth(tips[:,f],times)
    for p in range(4): gaps[:,p:p+1]=smooth(gaps[:,p:p+1],times)
    return {'angles':angles,'tips':tips,'gaps':gaps,'times':np.asarray(times)}


def motion_summary(series,ids):
    result=[];ids=np.asarray(sorted(set(ids)),dtype=int)
    for f in range(5):
        a=series['angles'][:,f].copy();t=series['tips'][:,f].copy()
        keep=np.zeros(len(a),bool);keep[ids]=True
        a[~keep]=np.nan;t[~keep]=np.nan
        good=np.isfinite(a[ids]).all(axis=1)
        span=(np.quantile(a[ids][good],.9,axis=0)-np.quantile(a[ids][good],.1,axis=0)) if good.any() else [np.nan]*3
        travel=np.zeros(3);tip_travel=0.;angle_duration=0.;tip_duration=0.
        for run in segments(a,series['times']):
            if len(run)>1:
                travel+=abs(np.diff(a[run],axis=0)).sum(axis=0)
                angle_duration+=series['times'][run[-1]]-series['times'][run[0]]
        for run in segments(t,series['times']):
            if len(run)>1:
                tip_travel+=np.linalg.norm(np.diff(t[run],axis=0),axis=1).sum()
                tip_duration+=series['times'][run[-1]]-series['times'][run[0]]
        result.append({'finger':FINGERS[f],'coverage':round(float(good.mean()),3) if len(ids) else 0.,
            'joint_range':[_number(v) for v in span],
            'joint_speed':[_number(v/angle_duration) for v in travel] if angle_duration else [None]*3,
            'local_tip_speed':round(float(tip_travel/tip_duration),3) if tip_duration else None})
    return result


def _number(value):
    return round(float(value),3) if np.isfinite(value) else None


def compare_pattern(learner,reference,mapping,ids,expected,observed):
    """Compare shape, independent motion and aperture; never choose by gap size."""
    li=np.asarray([i for i in ids if i in mapping],dtype=int)
    if not len(li): return None
    ri=np.asarray([mapping[int(i)] for i in li],dtype=int)
    ef=FINGERS.index(expected);of=FINGERS.index(observed)
    a=learner['angles'][li,of];b=reference['angles'][ri,ef]
    valid=np.isfinite(a).all(axis=1)&np.isfinite(b).all(axis=1)
    if valid.sum()<4: return None
    shape=float(np.median(abs(a[valid]-b[valid]))/25.)
    centered_a=a[valid]-np.median(a[valid],axis=0)
    centered_b=b[valid]-np.median(b[valid],axis=0)
    motion=float(np.median(abs(centered_a-centered_b))/15.)
    ta=learner['tips'][li,of];tb=reference['tips'][ri,ef]
    tv=np.isfinite(ta).all(axis=1)&np.isfinite(tb).all(axis=1)
    tip=float(np.median(np.linalg.norm((ta[tv]-np.median(ta[tv],axis=0))-(tb[tv]-np.median(tb[tv],axis=0)),axis=1))/.1) if tv.sum()>=4 else np.nan
    ga=learner['gaps'][li,PARTNERS.index(observed)];gb=reference['gaps'][ri,PARTNERS.index(expected)]
    gv=np.isfinite(ga)&np.isfinite(gb)
    gap=float(np.median(abs(ga[gv]-gb[gv]))/.15) if gv.sum()>=4 else np.nan
    components=[shape,motion,tip,gap]
    return [*_rounds(components),_number(np.nanmean(components)),round(float(valid.sum()/len(ids)),3)]


def _rounds(values):
    return [_number(v) for v in values]


def build_motion_evidence(raw,aspect,times,hands,sources,windows):
    """All finger/pair candidates on aligned signing phases; scores are advisory."""
    ids=[i for w in windows if w.get('role')=='signing' for i in range(w['frames'][0],w['frames'][1]+1)]
    if not ids: ids=[i for w in windows for i in range(w['frames'][0],w['frames'][1]+1)]
    profiles=[];matrices=[];local={}
    for side in hands:
        learner=hand_series(raw,aspect,side,times);refs={}
        for signer,source in sources.items():
            record=source['record']
            if record is not None:
                ref_raw=record['raw'];rt=np.arange(len(ref_raw))/float(record['row'].get('output_fps') or 30)
            else:
                ref_raw=np.asarray([source['frames'].get(i,np.zeros_like(raw[0])) for i in range(len(raw))]);rt=times
            refs[signer]=hand_series(ref_raw,source['aspect'],side,rt)
        actual=motion_summary(learner,ids)
        reference_summaries={s:motion_summary(v,[sources[s]['mapping'][i] for i in ids if i in sources[s]['mapping']]) for s,v in refs.items()}
        for f,item in enumerate(actual):
            pool=[v[f] for v in reference_summaries.values() if v[f]['coverage']>=.5]
            ranges=np.asarray([[np.nan if n is None else n for n in r['joint_range']] for r in pool])
            expected=np.nanmedian(ranges,axis=0) if len(ranges) else [np.nan]*3
            profiles.append([side,item['finger'],item['coverage'],item['joint_range'],item['joint_speed'],item['local_tip_speed'],_rounds(expected),len(pool)])
        for expected in PARTNERS:
            for observed in PARTNERS:
                scores=[v for s,ref in refs.items() if (v:=compare_pattern(learner,ref,sources[s]['mapping'],ids,expected,observed)) is not None]
                if not scores: continue
                values=np.asarray([[np.nan if v is None else v for v in row] for row in scores])
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning)
                    med=np.nanmedian(values,axis=0)
                matrices.append([side,expected,observed,*_rounds(med),len(scores)])
        local[side]={'learner':learner,'references':refs}
    return {'finger_motion_columns':['hand','finger','coverage','joint_range_deg','joint_speed_deg_per_second','palm_local_tip_speed_per_second','reference_joint_range_deg','reference_signers'],
        'finger_motion':profiles,
        'pattern_columns':['hand','reference_partner','learner_partner','joint_shape_error','joint_motion_error','palm_local_motion_error','gap_error','combined_error','coverage','reference_signers'],
        'pair_pattern_comparisons':matrices,
        'motion_policy':{'lower_pattern_error_means':'closer measured pattern, not correctness or a diagnosed partner',
            'joint_order':['base','middle','end'],'stationary_partner_allowed':True,
            'palm_compensation':'orthonormal wrist/MCP frame; local tip relative to own MCP and finger length',
            'missing_palm_frame':'local tip unknown; joint angles can remain available',
            'phase_context':'reference signing consensus' if any(w.get('role')=='signing' for w in windows) else 'uncertain'},
        '_local':local}
