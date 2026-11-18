"""Learning-only temporal geometry. No sign names or error catalogues."""
import numpy as np
from demo.teaching_evidence import _hand, _metric, _wrist, FINGERS, JOINTS


def segments(values, times):
    good = np.isfinite(values).all(axis=1)
    runs, current = [], []
    for i in range(len(values)):
        if not good[i] or (current and times[i]-times[current[-1]] > .1):
            if current: runs.append(current)
            current = []
        if good[i]: current.append(i)
    if current: runs.append(current)
    return runs


def smooth(values, times):
    result = np.array(values, copy=True)
    for run in segments(values, times):
        for j, i in enumerate(run):
            result[i] = np.median(values[run[max(0,j-1):j+2]], axis=0)
    return result


def events(values, times):
    """Opening/closing hysteresis events, computed before any time warp."""
    values = np.asarray(values, dtype=float).reshape(-1,1)
    smoothed = smooth(values, times)
    finite = np.isfinite(values[:,0])
    residual = (values-smoothed)[finite,0]
    mad = float(np.median(np.abs(residual-np.median(residual)))) if len(residual) else 0.
    threshold = max(.05, 3*mad)
    found = []
    for run in segments(smoothed, times):
        if len(run) < 2: continue
        anchor = extreme = run[0]; low_i=high_i=run[0]; direction = 0
        for i in run[1:]:
            delta = smoothed[i,0]-smoothed[extreme,0]
            if direction == 0:
                if smoothed[i,0]<smoothed[low_i,0]: low_i=i
                if smoothed[i,0]>smoothed[high_i,0]: high_i=i
                if smoothed[i,0]-smoothed[low_i,0]>=threshold and times[i]-times[low_i]>=.1:
                    anchor,extreme,direction=low_i,i,1
                elif smoothed[high_i,0]-smoothed[i,0]>=threshold and times[i]-times[high_i]>=.1:
                    anchor,extreme,direction=high_i,i,-1
                continue
            if direction*delta >= 0:
                extreme = i
            elif -direction*delta >= threshold and times[i]-times[extreme] >= .1:
                found.append({'kind': 'opening' if direction > 0 else 'closing',
                    'start': float(times[anchor]), 'end': float(times[extreme]),
                    'excursion': round(abs(float(smoothed[extreme,0]-smoothed[anchor,0])),3)})
                anchor, extreme, direction = extreme, i, -direction
        if direction and abs(smoothed[extreme,0]-smoothed[anchor,0]) >= threshold and times[extreme]-times[anchor] >= .1:
            found.append({'kind':'opening' if direction>0 else 'closing', 'start':float(times[anchor]),
                'end':float(times[extreme]), 'excursion':round(abs(float(smoothed[extreme,0]-smoothed[anchor,0])),3)})
    return {'events':found, 'opening_count':sum(e['kind']=='opening' for e in found),
            'closing_count':sum(e['kind']=='closing' for e in found), 'noise_mad':round(mad,4),
            'threshold':round(threshold,4), 'coverage':round(float(finite.mean()),3),
            'minimum':round(float(np.nanmin(values)),3) if finite.any() else None,
            'maximum':round(float(np.nanmax(values)),3) if finite.any() else None}


def angle(a,b):
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(a,b)/norm,-1,1)))) if norm > 1e-10 else np.nan


def measure(frame, aspect, spec):
    feature = spec['feature']
    if feature in ('movement_extent','movement_direction'):
        return _wrist(frame,aspect,spec['hand'])
    if feature == 'finger_coordination':
        spec = {**spec,'feature':'thumb_contact'}
    value = _metric(frame,aspect,{**spec,'expected_state':'right' if spec.get('axis')=='x' else 'higher'})
    if value is None or feature != 'finger_extension': return value
    joints = JOINTS[FINGERS.index(spec['finger'])]
    hand = _hand(frame,aspect,spec['hand'],list(joints))
    if hand is None: return None
    xyz,_ = hand; a,b,c,d = xyz[list(joints)]
    return np.r_[value, angle(xyz[0]-a,b-a), angle(a-b,c-b),angle(b-c,d-c)]


def frame_series(raw, aspect, spec, times):
    size = 6 if spec['feature']=='finger_extension' else 2 if spec['feature'] in ('movement_direction','movement_extent') else 1
    data = np.full((len(raw),size),np.nan)
    for i, frame in enumerate(raw):
        value = measure(frame,aspect,spec)
        if value is not None and np.isfinite(value).all(): data[i] = value
    return data, smooth(data,np.asarray(times))


def identity_free_signal(raw,aspect,hands):
    """Wrist position and finger-speed magnitude; finger identity is not warped."""
    n = len(raw); signal = np.full((n,len(hands)*3),np.nan)
    for h,hand in enumerate(hands):
        apertures = []
        for i,frame in enumerate(raw):
            wrist = _wrist(frame,aspect,hand)
            if wrist is not None: signal[i,3*h:3*h+2] = wrist
            fingers = []
            for finger in FINGERS:
                v = _metric(frame,aspect,{'feature':'finger_extension','hand':hand,'finger':finger})
                if v is not None: fingers.append(v[2]/180.)
            apertures.append(np.asarray(fingers))
        for i in range(1,n):
            a,b = apertures[i-1:i+1]
            if len(a)==5 and len(b)==5:
                # Sorted values make this timing signal insensitive to which
                # finger is substituted; diagnosis uses the named joint tracks.
                signal[i,3*h+2] = np.linalg.norm(np.sort(b)-np.sort(a))
    return signal


def temporal_alignment(raw,aspect,reference,ref_aspect,hands):
    a = identity_free_signal(raw,aspect,hands); b = identity_free_signal(reference,ref_aspect,hands)
    n,m = len(a),len(b)
    if n<2 or m<2: return None
    if np.isfinite(a).any(axis=1).sum()<2 or np.isfinite(b).any(axis=1).sum()<2: return None
    accum = np.full((n+1,m+1),np.inf);accum[0,0]=0
    back = {}
    for i in range(1,n+1):
        for j in range(1,m+1):
            if abs((i-1)/(n-1)-(j-1)/(m-1))>.2: continue
            valid = np.isfinite(a[i-1]) & np.isfinite(b[j-1])
            cost = float(np.mean(abs(a[i-1,valid]-b[j-1,valid]))) if valid.any() else 3.
            choices = (accum[i-1,j-1],accum[i-1,j]+.05,accum[i,j-1]+.05)
            move = int(np.argmin(choices));accum[i,j]=cost+choices[move];back[i,j]=move
    if not np.isfinite(accum[n,m]): return None
    i,j=n,m; pairs=[]
    while i>0 and j>0:
        pairs.append((i-1,j-1));move=back[i,j]
        i-=move!=2;j-=move!=1
    pairs.reverse()
    mapping = np.array([round(float(np.median([y for x,y in pairs if x==i]))) for i in range(n)])
    return mapping


def phase_roles(raw,aspect,hands):
    """Only mark spatial approach/return when motion supports that distinction."""
    n=len(raw); roles=['unclear']*n
    points=[]
    for frame in raw:
        wrists=[v for h in hands if (v:=_wrist(frame,aspect,h)) is not None]
        points.append(np.mean(wrists,axis=0) if wrists else [np.nan,np.nan])
    points=np.asarray(points)
    middle=points[n//3:max(n//3+1,2*n//3)]
    middle=middle[np.isfinite(middle).all(axis=1)]
    if not len(middle): return roles
    centre=np.median(middle,axis=0); distance=np.linalg.norm(points-centre,axis=1)
    radius=max(.15,3*float(np.median(np.linalg.norm(middle-centre,axis=1))))
    for i,d in enumerate(distance):
        if not np.isfinite(d): continue
        if d<=radius: roles[i]='signing'
        elif i<max(1,n//4) and i+1<n and distance[i+1]<d: roles[i]='approach'
        elif i>=3*n//4 and i>0 and d>distance[i-1]: roles[i]='return'
    return roles
