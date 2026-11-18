import copy
import json
from pathlib import Path
import unittest

from demo.landmark_analysis import build_evidence, interpret_findings
from demo.test_teaching_evidence import hand_clip, evidence_for
from demo.feedback_contract import normalize_primary

FIXTURES = Path(__file__).parent / 'fixtures'


def saved_bird():
    data=json.loads((Path(__file__).parent/'fixtures/saved_bird_attempt6.json').read_text())
    p=data['payload']
    lookup={r[0]:{'spec':p['specifications'][r[1]],'window':p['windows'][r[2]]['frames'],
        'actual':r[3],'reference_median':r[4],'coverage':r[8],'signers':r[9]} for r in p['rows']}
    return data,{'payload':p,'lookup':lookup}


class FeedbackContractTests(unittest.TestCase):
    @unittest.skipUnless((FIXTURES / 'saved_bird_attempt14.json').exists(), 'Local attempt fixture is not committed')
    def test_saved_attempt14_keeps_complete_coordination_and_withholds_unclear_postures(self):
        data=json.loads((Path(__file__).parent/'fixtures/saved_bird_attempt14.json').read_text())
        p=data['payload']
        lookup={r[0]:{'spec':p['specifications'][r[1]],'window':p['windows'][r[2]]['frames'],
            'actual':r[3],'reference_median':r[4],'coverage':r[8],'signers':r[9]} for r in p['rows']}
        evidence={'payload':p,'lookup':lookup}
        accepted,checks=interpret_findings(data,evidence)
        self.assertEqual(len(accepted),1)
        self.assertEqual(accepted[0]['feature'],'finger_coordination')
        self.assertEqual(accepted[0]['instruction'],
            'Move your right thumb together with your right index finger, not the middle finger.')
        self.assertIn('abbreviated',' '.join(checks[0]['instruction_checks']))
        self.assertEqual([c.get('error_code') for c in checks[1:]],['measurement_unclear','measurement_unclear'])
        for bad in ('Move your right thumb with your right middle finger, not the index finger.',
                    'Move your left thumb with your left index finger, not the middle finger.',
                    'Move your right thumb with your right index finger, not the ring finger.'):
            altered=copy.deepcopy(data)
            altered['findings']=altered['findings'][:1]
            altered['findings'][0]['instruction']=bad
            self.assertFalse(interpret_findings(altered,evidence)[0],bad)
        altered=copy.deepcopy(data)
        altered['findings']=altered['findings'][:1]
        altered['findings'][0]['instruction_clauses'][0]['evidence_windows']=[999]
        self.assertFalse(interpret_findings(altered,evidence)[0])

    def test_comparison_wording_repairs_preserve_action_and_anatomy(self):
        finding={'hand':'left','feature':'finger_extension','finger':'ring','expected_state':'extended'}
        for sentence in ('Extend your left ring finger to match the straight posture of the reference.',
                         'Extend your left ring finger as shown in the reference.',
                         'Extend your left ring finger like the demonstration.'):
            self.assertEqual(normalize_primary(sentence,finding)[0],'Extend your left ring finger.')
        for sentence in ('Extend your left ring finger to match the curled reference shape.',
                         'Extend your left ring finger to match the reference and curl your index finger.'):
            self.assertEqual(normalize_primary(sentence,finding)[0],sentence)
        self.assertFalse(normalize_primary('Extend your right ring finger as shown in the reference.',finding)[0])

    @unittest.skipUnless((FIXTURES / 'saved_bird_attempt6.json').exists(), 'Local attempt fixture is not committed')
    def test_unchanged_saved_bird_response_keeps_two_usable_findings(self):
        data,evidence=saved_bird()
        accepted,checks=interpret_findings(data,evidence)
        self.assertEqual({f['feature'] for f in accepted},{'finger_coordination'})
        pair=next(f for f in accepted if f['feature']=='finger_coordination')
        self.assertEqual(pair['related_finger'],'index');self.assertEqual(pair['observed_finger'],'middle')
        self.assertEqual({evidence['lookup'][i]['spec']['related_finger'] for i in pair['evidence_ids']},{'index','middle'})
        self.assertIn('Straighten your right index finger joints.',pair['instruction'])
        self.assertEqual(checks[1]['status'],'grouped')
        self.assertTrue(checks[0]['evidence_resolution']);self.assertTrue(checks[1]['instruction_checks'])
        self.assertEqual(checks[2]['status'],'not_established')
        self.assertEqual(checks[2]['error_code'],'numerical_claim_invalid')

    @unittest.skipUnless((FIXTURES / 'saved_bird_attempt6.json').exists(), 'Local attempt fixture is not committed')
    def test_semantic_windows_resolve_both_pairs_without_model_row_ids(self):
        data,evidence=saved_bird();f=copy.deepcopy(data['findings'][0])
        f.pop('evidence_ids');f['evidence_windows']=[0,1]
        f['comparisons']=[{'window':0,'related_finger':'middle','channel':0,'relation':'higher'}]
        f['instruction_clauses'][0].pop('evidence_ids');f['instruction_clauses'][0]['evidence_windows']=[0,1]
        accepted,_=interpret_findings({'findings':[f]},evidence)
        self.assertEqual(len(accepted),1)
        self.assertEqual(accepted[0]['evidence_windows_resolved'],[0,1])
        f['evidence_windows']=[999]
        self.assertFalse(interpret_findings({'findings':[f]},evidence)[0])

    @unittest.skipUnless((FIXTURES / 'saved_bird_attempt6.json').exists(), 'Local attempt fixture is not committed')
    def test_contradictory_partner_advice_does_not_hide_valid_correction(self):
        data,evidence=saved_bird();pair=copy.deepcopy(data['findings'][0])
        contact={'feature':'thumb_contact','hand':'right','finger':'thumb','related_finger':'middle',
            'observed_state':'separated','expected_state':'touching','evidence_windows':[0,1],
            'instruction':'Bring your thumb closer to your middle finger.',
            'instruction_clauses':[{'text':'Bring your thumb closer to your middle finger.',
                'evidence_windows':[0,1],'targets':[]}]}
        accepted,checks=interpret_findings({'findings':[contact,pair]},evidence)
        self.assertEqual(len(accepted),1)
        self.assertEqual(accepted[0]['feature'],'finger_coordination')
        self.assertEqual(checks[0]['error_code'],'conflicting_findings')

    def test_left_and_right_findings_for_one_two_handed_attempt(self):
        ref=hand_clip();ref[:,54:75]=hand_clip('right')[:,54:75]
        raw=hand_clip(extended=['index']);raw[:,54:75]=hand_clip('right',extended=['middle'])[:,54:75]
        evidence=build_evidence(raw,4/3,evidence_for(ref,others=[ref.copy()]),['left','right'])
        findings=[]
        for side,finger in [('left','index'),('right','middle')]:
            findings.append({'feature':'finger_extension','hand':side,'finger':finger,
                'observed_state':'extended','expected_state':'curled','evidence_windows':[2,3],
                'instruction':f'Curl your {finger} finger to match the curled reference shape.',
                'instruction_clauses':[{'text':f'Curl your {finger} finger to match the curled reference shape.',
                    'evidence_windows':[2,3],'targets':[]}]})
        accepted,_=interpret_findings({'findings':findings},evidence)
        self.assertEqual({f['hand'] for f in accepted},{'left','right'})
        for f in accepted:
            self.assertIn('your '+f['hand'],f['instruction']);self.assertNotIn('reference',f['instruction'])
            self.assertTrue(all(evidence['lookup'][i]['spec']['hand']==f['hand'] for i in f['evidence_ids']))
        findings[0]['instruction_clauses'][0]['text']='Curl your right index finger.'
        accepted,checks=interpret_findings({'findings':findings},evidence)
        self.assertEqual([f['hand'] for f in accepted],['right'])
        self.assertEqual(checks[0]['error_code'],'instruction_inconsistent')

    @unittest.skipUnless((FIXTURES / 'saved_bird_attempt6.json').exists(), 'Local attempt fixture is not committed')
    def test_primary_cannot_cite_another_window_or_change_quoted_numbers(self):
        data,evidence=saved_bird();f=copy.deepcopy(data['findings'][1])
        f.pop('evidence_ids');f['evidence_windows']=[1]
        f['instruction_clauses'][0].pop('evidence_ids');f['instruction_clauses'][0]['evidence_windows']=[2]
        f['comparisons']=[]
        self.assertFalse(interpret_findings({'findings':[f]},evidence)[0])
        f['instruction_clauses'][0]['evidence_windows']=[1]
        f['claims']=[{'window':1,'channel':2,'field':'actual','value':999}]
        self.assertFalse(interpret_findings({'findings':[f]},evidence)[0])

    def test_supported_fingers_form_one_instruction_without_inventing_others(self):
        from demo.learning import LearningCatalog, _vlm_overlay
        import numpy as np
        ref=hand_clip(extended=['index','middle','ring','pinky'])
        for affected in (('index','middle','ring','pinky'),('ring','pinky')):
            raw=hand_clip(extended=[finger for finger in ('index','middle','ring','pinky') if finger not in affected])
            evidence=build_evidence(raw,4/3,evidence_for(ref,others=[ref.copy()]),['left'])
            proposals=[]
            for finger in affected:
                ids=[i for i,row in evidence['lookup'].items() if row['spec']['feature']=='finger_extension'
                    and row['spec']['hand']=='left' and row['spec']['finger']==finger][2:5]
                sentence=f'Straighten your left {finger} finger so it does not fold down.'
                proposals.append({'feature':'finger_extension','hand':'left','finger':finger,'related_finger':'',
                    'observed_state':'curled','expected_state':'extended','evidence_ids':ids,
                    'joint_focus':'middle','difference':'The finger bends during the sign.',
                    'instruction':sentence,'instruction_clauses':[{'text':sentence,'evidence_ids':ids,
                        'targets':[{'hand':'left','finger':finger,'state':'extended'}]}]})
            accepted,checks=interpret_findings({'findings':proposals},evidence)
            self.assertEqual(len(accepted),1)
            self.assertEqual(accepted[0]['fingers'],list(affected))
            self.assertEqual(sum(c['status'] in ('model_assessment','grouped') for c in checks),len(affected))
            self.assertNotIn('fold down',accepted[0]['instruction'])
            focus=LearningCatalog._validated_vlm_focus({'findings':accepted},raw,
                {'timestamps':np.arange(len(raw))/30},None,None)
            self.assertEqual(focus['fingers'],list(affected))
            guide=_vlm_overlay(raw,4/3,{'timestamps':np.arange(len(raw))/30},focus)
            self.assertEqual(guide['fingers'],list(affected))
        bad=copy.deepcopy(proposals[0]);bad['instruction']='Fold your left ring finger into your palm.'
        bad['instruction_clauses'][0]['text']=bad['instruction']
        self.assertFalse(interpret_findings({'findings':[bad]},evidence)[0])

    def test_opposite_finger_actions_share_one_instruction_and_highlight(self):
        from demo.learning import LearningCatalog, _vlm_overlay
        import numpy as np
        ref=hand_clip('right',extended=['index'])
        raw=hand_clip('right',extended=['middle'])
        evidence=build_evidence(raw,4/3,evidence_for(ref,others=[ref.copy()]),['right'])
        proposals=[]
        for finger,observed,expected,action in (
                ('index','curled','extended','Straighten'),
                ('middle','extended','curled','Curl')):
            ids=[i for i,row in evidence['lookup'].items() if row['spec']['feature']=='finger_extension'
                and row['spec']['hand']=='right' and row['spec']['finger']==finger][2:5]
            sentence=f'{action} your right {finger} finger.'
            proposals.append({'feature':'finger_extension','hand':'right','finger':finger,'related_finger':'',
                'observed_state':observed,'expected_state':expected,'evidence_ids':ids,
                'joint_focus':'middle','difference':'The finger posture differs.',
                'instruction':sentence,'instruction_clauses':[{'text':sentence,'evidence_ids':ids,
                    'targets':[{'hand':'right','finger':finger,'state':expected}]}]})
        accepted,checks=interpret_findings({'findings':proposals},evidence)
        self.assertEqual(len(accepted),1)
        self.assertEqual(accepted[0]['fingers'],['index','middle'])
        self.assertEqual(accepted[0]['instruction'],
            'Straighten your right index finger and curl your right middle finger toward your palm.')
        self.assertEqual([item['status'] for item in checks],['model_assessment','grouped'])
        self.assertEqual(checks[1]['grouped_into'],accepted[0]['id'])
        metadata={'timestamps':np.arange(len(raw))/30}
        focus=LearningCatalog._validated_vlm_focus({'findings':accepted},raw,metadata,None,None)
        self.assertEqual(focus['fingers'],['index','middle'])
        self.assertEqual(_vlm_overlay(raw,4/3,metadata,focus)['fingers'],['index','middle'])

    def test_posture_grouping_does_not_join_different_times_or_hands(self):
        from demo.feedback_contract import group_adjustments
        base={'id':'index','feature':'finger_extension','hand':'right','finger':'index',
            'expected_state':'extended','learner_frame_ids':[10,20]}
        later={**base,'id':'middle','finger':'middle','expected_state':'curled',
            'learner_frame_ids':[21,30]}
        other_hand={**base,'id':'left-middle','hand':'left','finger':'middle',
            'expected_state':'curled'}
        self.assertEqual(len(group_adjustments([base.copy(),later],[])),2)
        self.assertEqual(len(group_adjustments([base.copy(),other_hand],[])),2)


if __name__=='__main__': unittest.main()
