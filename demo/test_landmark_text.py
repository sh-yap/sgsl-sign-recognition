import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from demo.landmark_analysis import build_evidence, interpret_findings
from demo.test_teaching_evidence import hand_clip, evidence_for
from demo.learning import LearningCatalog, describe
from demo.vlm import QwenLandmarkAssessor, VLMUnavailable


class LandmarkTextTests(unittest.TestCase):
    def test_one_weak_citation_does_not_discard_three_fully_tracked_intervals(self):
        ev = self.evidence(hand_clip(extended=['index']))
        f = self.finding(ev, 'index')
        ids = [i for i, r in ev['lookup'].items() if r['spec']['feature'] == 'finger_extension' and r['spec']['finger'] == 'index'][:4]
        f['evidence_ids'] = ids
        ev['lookup'][ids[0]]['coverage'] = .364
        for i in ids[1:]: ev['lookup'][i]['coverage'] = 1.
        result, checks = interpret_findings({'findings': [f]}, ev)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['evidence_ids'], ids[1:])
        self.assertEqual(checks[0]['discarded_evidence_ids'], ids[:1])
        self.assertEqual(result[0]['learner_frame_ids'][0], ev['lookup'][ids[1]]['window'][0])
        for i in ids: ev['lookup'][i]['coverage'] = .364
        self.assertFalse(interpret_findings({'findings': [f]}, ev)[0])

    def test_replay_does_not_bridge_a_discarded_tracking_gap(self):
        ev = self.evidence(hand_clip(extended=['index']))
        f = self.finding(ev, 'index')
        ids = f['evidence_ids']
        ev['lookup'][ids[1]]['coverage'] = .2
        result, checks = interpret_findings({'findings': [f]}, ev)
        self.assertEqual(len(result), 1)
        self.assertEqual(len(checks[0]['replay_evidence_ids']), 1)
        start, end = result[0]['learner_frame_ids']
        gap = ev['lookup'][ids[1]]['window']
        self.assertTrue(end < gap[0] or start > gap[1])

    def evidence(self, raw=None):
        ref = hand_clip()
        raw = ref if raw is None else raw
        return build_evidence(raw, 4/3, evidence_for(ref, others=[ref.copy()]), ['left'])

    def finding(self, ev, finger='pinky'):
        ids = [i for i, r in ev['lookup'].items() if r['spec']['feature'] == 'finger_extension' and r['spec']['finger'] == finger]
        return {'feature': 'finger_extension', 'hand': 'left', 'finger': finger,
            'observed_state': 'extended', 'expected_state': 'curled', 'related_finger': '',
            'evidence_ids': ids[2:5], 'difference': 'The finger is more extended during this interval.',
            'instruction': f'Curl your left {"little" if finger == "pinky" else finger} finger toward your palm.'}

    def test_all_fingers_and_missing_values_without_diagnoses(self):
        ev = self.evidence()
        self.assertEqual({s['finger'] for s in ev['payload']['specifications'] if s['feature']=='finger_extension'},
                         {'thumb','index','middle','ring','pinky'})
        self.assertNotIn('candidates', ev['payload'])
        self.assertNotIn('instruction', json.dumps(ev['payload']))
        self.assertEqual(len(ev['payload']['traces']),len(ev['payload']['specifications']))
        self.assertTrue(all('signers' in trace for trace in ev['payload']['traces']))
        self.assertEqual(ev['payload']['omitted_dense_traces'],[])
        raw = hand_clip(); raw[:,33:54] = 0
        missing = self.evidence(raw)
        self.assertTrue(all(r['actual'] is None for r in missing['lookup'].values()))

    def test_no_range_veto_but_citations_claims_and_anatomy_are_checked(self):
        ev = self.evidence(hand_clip(extended=['pinky']))
        f = self.finding(ev)
        accepted, _ = interpret_findings({'findings':[f]}, ev)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0]['verification_status'], 'model_assessment')
        for change in ({'finger':'index'}, {'evidence_ids':[99999]},
                       {'observed_state':'curled','expected_state':'curled'},
                       {'claims':[{'evidence_id':f['evidence_ids'][0], 'field':'actual','channel':0,'value':999}]}):
            self.assertFalse(interpret_findings({'findings':[{**f,**change}]}, ev)[0])

    def test_transport_is_text_only_and_cannot_inherit_visual_model(self):
        with patch.dict('os.environ', {'SGSL_QWEN_MODEL':'qwen3-vl-plus'}, clear=True):
            assessor = QwenLandmarkAssessor(api_key='test', base_url='https://workspace.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1')
        self.assertEqual(assessor.model,'qwen3.8-flash')
        response={'choices':[{'finish_reason':'stop','message':{'content':'{"outcome":"within_range","findings":[]}'}}]}
        with patch.object(assessor,'_request_with_retry',return_value=(response,1)) as request:
            assessor.assess('apple','default',[{'image':b'private'}],[{'image':b'private'}],self.evidence()['payload'])
        body=request.call_args.args[0].data
        payload=json.loads(body)
        self.assertEqual(payload['max_tokens'],4096)
        self.assertEqual(payload['model'],'qwen3.8-flash')
        self.assertFalse(payload['enable_thinking'])
        self.assertLessEqual(len(body),65536)
        self.assertNotIn('max_completion_tokens',payload)
        self.assertEqual(len(payload['messages'][0]['content']),1)
        self.assertNotIn('image_url',body.decode())
        self.assertNotIn('learner_frame_ids',body.decode())
        schema=assessor.output_schema()['properties']['findings']['items']
        self.assertIn('evidence_windows',schema['required'])
        self.assertNotIn('evidence_ids',schema['properties'])
        with patch.object(assessor,'_request_with_retry') as request:
            with self.assertRaises(VLMUnavailable):
                assessor.assess('apple','default',[],[],{'large_evidence':'x'*100000})
            request.assert_not_called()

    def test_success_separates_sources_and_retry_reuses_evidence(self):
        ref=hand_clip(); raw=hand_clip(extended=['pinky']); ev=self.evidence(raw)
        record={'raw':ref,'aspect':4/3,'description':describe(ref,4/3),'row':{'variant':'default','signer':'s1'}}
        c=object.__new__(LearningCatalog); c.reference_records=lambda _: [record]
        c.hand_policy=lambda *a: {'active_hands':['left']}; c.component_calibration=lambda *a: {}
        calls=[]
        def assess(*args,**kwargs):
            calls.append(args[4]); return {'outcome':'adjustment','findings':[self.finding(ev)]}
        c.vlm=SimpleNamespace(enabled=True,mode='text',provider='qwen_text',model='test',assess=assess)
        decision={'status':'ok','decision':{'state':'accepted','label':'apple'},'active_interval':{'trim_start':0,'trim_end':39}}
        with patch('demo.learning.build_evidence',return_value=ev) as builder:
            result=c.assess('apple',decision,raw,4/3,{'timestamps':np.arange(40)/30})
            retry=c.retry_analysis(result['analysis_retry_id'])
        self.assertEqual(builder.call_count,1)
        self.assertEqual(len(calls),2)
        self.assertIs(calls[0],calls[1])
        self.assertEqual(result['feedback_source'],'qwen_text')
        self.assertEqual(result['findings'][0]['verification_status'],'model_assessment')
        self.assertEqual(retry['findings'][0]['focus']['finger'],'pinky')
        self.assertNotIn('frame_images',result['analysis'])


if __name__=='__main__': unittest.main()
