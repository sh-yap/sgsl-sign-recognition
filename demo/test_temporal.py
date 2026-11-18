import unittest
import json
from pathlib import Path
import numpy as np
from demo.temporal import events, measure, temporal_alignment
from demo.landmark_analysis import build_evidence, interpret_findings
from demo.test_teaching_evidence import hand_clip, evidence_for
from demo.learning import LearningCatalog, _vlm_overlay, _review_payload

SAVED_ATTEMPTS = Path(__file__).parent / 'fixtures' / 'landmark_text_v1_regressions.json'


class TemporalTests(unittest.TestCase):
    @unittest.skipUnless(SAVED_ATTEMPTS.exists(), 'Local attempt fixtures are not committed')
    def test_saved_exports_do_not_add_unsupported_group_instructions(self):
        fixture=json.loads((Path(__file__).parent/'fixtures/landmark_text_v1_regressions.json').read_text())
        for case in fixture['cases']:
            payload=case['payload'];lookup={}
            for row in payload['rows']:
                lookup[row[0]]={'spec':payload['specifications'][row[1]],'window':payload['windows'][row[2]]['frames'],
                    'actual':row[3],'reference_median':row[4],'coverage':row[8],'signers':row[9]}
            evidence={'payload':payload,'lookup':lookup}
            accepted,_=interpret_findings({'findings':case['findings']},evidence)
            self.assertTrue(accepted,case['name'])
            for finding in accepted:
                self.assertNotIn('other fingers',finding['instruction'])
                self.assertNotIn('temporal_local',evidence)

    def test_correct_control_retains_zero_difference_and_full_joint_channels(self):
        ref=hand_clip();ev=build_evidence(ref,4/3,evidence_for(ref,others=[ref.copy()]),['left'])
        self.assertTrue(all(s['strength']==0 for s in ev['payload']['ranked_temporal_evidence']))
        rows=[r for r in ev['payload']['rows'] if ev['payload']['specifications'][r[1]]['feature']=='finger_extension']
        self.assertTrue(all(len(r[3])==6 for r in rows))

    def test_identical_medians_do_not_erase_opening_and_closing(self):
        times=np.arange(121)/30
        moving=.5+.35*np.cos(times*np.pi)
        stationary=np.full(len(times),np.median(moving))
        motion=events(moving,times);still=events(stationary,times)
        self.assertGreaterEqual(motion['closing_count'],2)
        self.assertGreaterEqual(motion['opening_count'],2)
        self.assertEqual(still['opening_count']+still['closing_count'],0)
        missing=moving.copy();missing[10:110]=np.nan
        self.assertFalse(any(e['start']<1 and e['end']>3 for e in events(missing,times)['events']))

    def test_base_knuckle_angle_is_separate_from_end_joint_bend(self):
        raw=hand_clip(extended=['index'])
        spec={'feature':'finger_extension','hand':'left','finger':'index'}
        first=measure(raw[0],4/3,spec)
        frame=raw[0].copy();mcp=frame[38,:3].copy()
        # Rotate the straight index chain at its base, preserving joint angles.
        for j in (39,40,41):
            d=frame[j,:3]-mcp; frame[j,:3]=mcp+np.array([-d[1]*.75,d[0]/.75,d[2]])
        second=measure(frame,4/3,spec)
        self.assertAlmostEqual(first[4],second[4],places=3)
        self.assertGreater(abs(first[3]-second[3]),20)

    def test_wrong_partner_motion_is_present_as_coordination_evidence(self):
        ref=hand_clip(); times=np.arange(len(ref))/30
        for i,t in enumerate(times):
            thumb=ref[i,37,:2].copy()
            ref[i,41,:2]=thumb+[0,.08+.06*np.cos(t*4*np.pi)]
        learner=ref.copy()
        learner[:,[40,41]]=ref[:,[44,45]]
        learner[:,[44,45]]=ref[:,[40,41]]
        ev=build_evidence(learner,4/3,evidence_for(ref,others=[ref.copy()]),['left'])
        pair=ev['payload']['coordination_comparisons'][0]
        self.assertNotIn('reference_most_active_partner',pair)
        self.assertNotIn('learner_most_active_partner',pair)
        self.assertEqual(len(ev['payload']['pair_pattern_comparisons']),16)
        coord=next(s for s in ev['payload']['ranked_temporal_evidence'] if ev['payload']['specifications'][s['specification']]['feature']=='finger_coordination' and ev['payload']['specifications'][s['specification']]['related_finger']=='index')
        observed=next(s for s in ev['payload']['ranked_temporal_evidence'] if ev['payload']['specifications'][s['specification']]['feature']=='finger_coordination' and ev['payload']['specifications'][s['specification']]['related_finger']=='middle')
        f={'feature':'finger_coordination','hand':'left','finger':'thumb','related_finger':'index',
           'observed_finger':'middle','observed_state':'wrong_partner','expected_state':'use_reference_partner',
           'evidence_ids':coord['evidence_ids'][2:4]+observed['evidence_ids'][2:4], 'instruction':'Use your left thumb and index finger instead of your middle finger.'}
        accepted,_=interpret_findings({'findings':[f]},ev)
        self.assertEqual(len(accepted),1)
        self.assertEqual(accepted[0]['observed_finger'],'middle')
        metadata={'timestamps':times.tolist()}
        focus=LearningCatalog._validated_vlm_focus({'findings':accepted},learner,metadata,{},None)
        overlay=_vlm_overlay(learner,4/3,metadata,focus)
        replay=_review_payload(learner,4/3,metadata,focus,overlay,2)
        self.assertEqual(replay['guide']['observed_finger'],'middle')
        self.assertEqual(replay['guide']['related_finger'],'index')
        self.assertEqual(replay['guide']['guide_type'],'evidence_only')
        f['evidence_ids']=coord['evidence_ids'][2:5]
        f['observed_finger']='ring'
        self.assertFalse(interpret_findings({'findings':[f]},ev)[0])

    def test_pinky_deviation_is_ranked_and_all_fingers_remain(self):
        ref=hand_clip();raw=hand_clip(extended=['pinky'])
        ev=build_evidence(raw,4/3,evidence_for(ref,others=[ref.copy()]),['left'])
        ranking=ev['payload']['ranked_temporal_evidence']
        fingers=[ev['payload']['specifications'][r['specification']]['finger'] for r in ranking if ev['payload']['specifications'][r['specification']]['feature']=='finger_extension']
        self.assertEqual(fingers[0],'pinky')
        self.assertEqual(set(fingers),{'thumb','index','middle','ring','pinky'})
        self.assertTrue(ev['temporal_local'])

    def test_unsupported_other_finger_clause_is_removed(self):
        ref=hand_clip();raw=hand_clip(extended=['index'])
        ev=build_evidence(raw,4/3,evidence_for(ref,others=[ref.copy()]),['left'])
        idx=[i for i,m in ev['lookup'].items() if m['spec']['feature']=='finger_extension' and m['spec']['finger']=='index'][2:5]
        f={'feature':'finger_extension','hand':'left','finger':'index','observed_state':'extended','expected_state':'curled',
           'evidence_ids':idx,'instruction':'Curl your left index finger, keeping other fingers extended.',
           'instruction_clauses':[{'text':'Curl your left index finger.','evidence_ids':idx,'targets':[]},
             {'text':'Keep other fingers extended.','evidence_ids':idx,'targets':[]}]}
        accepted,checks=interpret_findings({'findings':[f]},ev)
        self.assertEqual(accepted[0]['instruction'],'Curl your left index finger.')
        self.assertTrue(checks[0]['instruction_checks'])
        f['comparisons']=[{'evidence_id':idx[0],'channel':2,'relation':'lower'}]
        self.assertFalse(interpret_findings({'findings':[f]},ev)[0])
        f.pop('comparisons')
        f['instruction_clauses'][0]['text']='Straighten your left index finger.'
        self.assertFalse(interpret_findings({'findings':[f]},ev)[0])

    def test_alignment_is_ordered_and_does_not_change_recognition(self):
        ref=hand_clip();slow=ref[np.rint(np.linspace(0,len(ref)-1,65)).astype(int)]
        path=temporal_alignment(slow,4/3,ref,4/3,['left'])
        self.assertEqual(path[0],0);self.assertEqual(path[-1],len(ref)-1)
        self.assertTrue((np.diff(path)>=0).all())


if __name__=='__main__': unittest.main()
