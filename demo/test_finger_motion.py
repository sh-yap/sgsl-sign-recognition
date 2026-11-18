import copy
import json
from pathlib import Path
import unittest
import numpy as np

from demo.finger_motion import hand_series, motion_summary
from demo.landmark_analysis import build_evidence, interpret_findings
from demo.feedback_contract import normalize_primary
from demo.assessment_consistency import direction_check
from demo.test_teaching_evidence import hand_clip, evidence_for
from demo.teaching_evidence import FINGERS, JOINTS

FIXTURES = Path(__file__).parent / 'fixtures'


def moving_hand(active='index',thumb_only=False,side='left'):
    raw=np.repeat(hand_clip(side)[:1],90,axis=0)
    offset=33 if side=='left' else 54
    for i,frame in enumerate(raw):
        for finger,joints in zip(FINGERS,JOINTS):
            a=frame[offset+joints[0],:3].copy()
            theta=1.1
            if (finger==active and not thumb_only) or (finger=='thumb' and thumb_only):
                theta=.1+.9*(.5+.5*np.sin(i*2*np.pi/30))
            b=a+[0,-.035,0]
            c=b+[.025*np.sin(theta),-.025*np.cos(theta),0]
            d=c+[.02*np.sin(2*theta),-.02*np.cos(2*theta),0]
            for j,point in zip(joints,[a,b,c,d]): frame[offset+j,:3]=point
    return raw


class FingerMotionTests(unittest.TestCase):
    @unittest.skipUnless((FIXTURES / 'saved_bird_attempt16.json').exists(), 'Local attempt fixture is not committed')
    def test_saved_attempt16_uses_supported_joint_without_reversing_ring(self):
        data=json.loads((Path(__file__).parent/'fixtures/saved_bird_attempt16.json').read_text())
        p=data['payload'];lookup={r[0]:{'spec':p['specifications'][r[1]],'window':p['windows'][r[2]]['frames'],
            'actual':r[3],'reference_median':r[4],'coverage':r[8],'signers':r[9]} for r in p['rows']}
        accepted,checks=interpret_findings(data,{'payload':p,'lookup':lookup})
        self.assertEqual({f['finger'] for f in accepted},{'middle'})
        self.assertIn('index finger and curl your right middle finger', accepted[0]['instruction'])
        self.assertEqual(checks[0]['direction_check']['joint_focus'],'base')
        self.assertEqual(checks[0]['direction_check']['resolved_joint'],'middle')
        self.assertEqual(checks[1]['error_code'],'measurement_contradiction')
        self.assertEqual(checks[2]['status'],'grouped')
        explicit=copy.deepcopy(data)
        explicit['findings']=[explicit['findings'][0]]
        explicit['findings'][0]['instruction']='Fold your right middle finger at the base knuckle.'
        explicit['findings'][0]['instruction_clauses'][0]['text']=explicit['findings'][0]['instruction']
        self.assertFalse(interpret_findings(explicit,{'payload':p,'lookup':lookup})[0])

    @unittest.skipUnless((FIXTURES / 'saved_bird_attempt11.json').exists(), 'Local attempt fixture is not committed')
    def test_saved_attempt11_repairs_style_without_inventing_middle_correction(self):
        data=json.loads((Path(__file__).parent/'fixtures/saved_bird_attempt11.json').read_text())
        p=data['payload'];lookup={r[0]:{'spec':p['specifications'][r[1]],'window':p['windows'][r[2]]['frames'],
            'actual':r[3],'reference_median':r[4],'coverage':r[8],'signers':r[9]} for r in p['rows']}
        accepted,checks=interpret_findings(data,{'payload':p,'lookup':lookup})
        self.assertEqual(len(accepted),1)
        self.assertEqual(accepted[0]['finger'],'ring')
        self.assertEqual(accepted[0]['instruction'],'Extend your right ring finger.')
        self.assertEqual(checks[0]['error_code'],'measurement_unclear')
        self.assertEqual(checks[2]['error_code'],'coordination_underspecified')
        self.assertIn('both index',checks[2]['reason'])

    def test_rigid_translation_and_rotation_do_not_create_finger_motion(self):
        raw=moving_hand();times=np.arange(len(raw))/30
        transformed=raw.copy();theta=.45
        rotation=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]])
        for i in range(len(raw)):
            xyz=raw[i,33:54,:3]*[4/3,1,4/3];origin=xyz[0].copy()
            transformed[i,33:54,:3]=((xyz-origin)@rotation.T+origin+[.02,.03,0])/[4/3,1,4/3]
        a=hand_series(raw,4/3,'left',times);b=hand_series(transformed,4/3,'left',times)
        np.testing.assert_allclose(a['tips'],b['tips'],atol=1e-5,equal_nan=True)
        # Input landmarks are float32; the rigid round-trip has sub-millidegree error.
        np.testing.assert_allclose(a['angles'],b['angles'],atol=.001,equal_nan=True)

    def test_thumb_motion_does_not_label_a_stationary_finger_as_active(self):
        raw=moving_hand(thumb_only=True);times=np.arange(len(raw))/30
        series=hand_series(raw,4/3,'left',times)
        summary=motion_summary(series,list(range(len(raw))))
        self.assertGreater(max(summary[0]['joint_range']),30)
        for finger in summary[1:]: self.assertLess(max(finger['joint_range']),.001)
        evidence=build_evidence(raw,4/3,evidence_for(raw,others=[raw.copy()]),['left'])
        pair=evidence['payload']['coordination_comparisons'][0]
        self.assertNotIn('learner_most_active_partner',pair)
        self.assertTrue(evidence['payload']['motion_policy']['stationary_partner_allowed'])
        matches=[r for r in evidence['payload']['pair_pattern_comparisons'] if r[1]==r[2]]
        self.assertTrue(matches)
        self.assertTrue(all(r[7]<.001 for r in matches))

    def test_swapped_joint_action_matches_reference_pattern_without_sign_rule(self):
        ref=moving_hand('index');learner=moving_hand('middle')
        evidence=build_evidence(learner,4/3,evidence_for(ref,others=[ref.copy()]),['left'])
        rows=[r for r in evidence['payload']['pair_pattern_comparisons'] if r[1]=='index']
        scores={r[2]:r[7] for r in rows}
        self.assertLess(scores['middle'],scores['index'])
        self.assertNotIn('reference_most_active_partner',evidence['payload']['coordination_comparisons'][0])

    def test_missing_hand_samples_are_not_filled_or_joined(self):
        raw=moving_hand();raw[25:45,33:54,3]=0
        series=hand_series(raw,4/3,'left',np.arange(len(raw))/30)
        self.assertTrue(np.isnan(series['angles'][25:45]).all())
        self.assertTrue(np.isnan(series['tips'][25:45]).all())
        self.assertLess(motion_summary(series,list(range(len(raw))))[1]['coverage'],1)

    def test_mixed_joint_directions_need_specific_target(self):
        windows=[{'id':i,'frames':[i*5,i*5+4],'role':'signing'} for i in range(3)]
        moments=[{'window':w['frames'],'actual':[1,1,100,100,160,100],
            'reference_median':[1,1,100,100,100,160]} for w in windows]
        finding={'feature':'finger_extension','expected_state':'extended'}
        self.assertEqual(direction_check(finding,moments,windows)['status'],'mixed')
        self.assertEqual(direction_check({**finding,'joint_focus':'end'},moments,windows)['status'],'supported')
        self.assertEqual(direction_check({**finding,'joint_focus':'middle'},moments,windows)['status'],'contradicted')

    @unittest.skipUnless((FIXTURES / 'saved_bird_attempt10.json').exists(), 'Local attempt fixture is not committed')
    def test_saved_reversed_advice_is_withheld_and_not_automatically_inverted(self):
        data=json.loads((Path(__file__).parent/'fixtures/saved_bird_attempt10.json').read_text())
        p=data['payload'];lookup={r[0]:{'spec':p['specifications'][r[1]],'window':p['windows'][r[2]]['frames'],
            'actual':r[3],'reference_median':r[4],'coverage':r[8],'signers':r[9]} for r in p['rows']}
        accepted,checks=interpret_findings(data,{'payload':p,'lookup':lookup})
        self.assertFalse(any(f['finger']=='middle' and f['expected_state']=='extended' for f in accepted))
        self.assertEqual(checks[0]['error_code'],'measurement_contradiction')
        self.assertEqual(checks[0]['direction_check']['status'],'contradicted')
        self.assertTrue(all(c['status']!='model_assessment' for c in checks))

    def test_teacher_wording_removes_jargon_without_reversing_action(self):
        finding={'hand':'right','expected_state':'extended'}
        plain,_=normalize_primary('Straighten the right middle finger from the base knuckle.',finding)
        self.assertEqual(plain,'Straighten the right middle finger.')
        plain,_=normalize_primary('Open the right ring finger by extending the PIP and DIP joints.',finding)
        self.assertEqual(plain,'Straighten the right ring finger.')
        plain,_=normalize_primary('Maintain the extension of the right index finger.',finding)
        self.assertEqual(plain,'Keep your right index finger straight.')

    @unittest.skipUnless((FIXTURES / 'saved_bird_attempt8.json').exists(), 'Local attempt fixture is not committed')
    def test_plain_straight_instruction_is_accepted_when_direction_is_supported(self):
        from demo.test_bounded_feedback import saved_attempt
        data,evidence=saved_attempt();finding=copy.deepcopy(data['findings'][1])
        finding['instruction_clauses'][0]['text']='Maintain the extension of the right index finger.'
        accepted,checks=interpret_findings({'findings':[finding]},evidence)
        self.assertEqual(accepted[0]['instruction'],'Keep your right index finger straight.')
        self.assertEqual(checks[0]['direction_check']['status'],'supported')


if __name__=='__main__':unittest.main()
