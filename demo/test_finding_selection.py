import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from demo.landmark_analysis import build_evidence, interpret_findings
from demo.learning import LearningCatalog, describe
from demo.test_teaching_evidence import hand_clip, evidence_for
from demo.test_feedback_contract import saved_bird
from demo.vlm import QwenLandmarkAssessor

FIXTURES = Path(__file__).parent / 'fixtures'


class FindingSelectionTests(unittest.TestCase):
    @unittest.skipUnless((FIXTURES / 'saved_bird_attempt9.json').exists(), 'Local attempt fixture is not committed')
    def test_saved_posture_only_response_does_not_invent_coordination(self):
        data=json.loads((Path(__file__).parent/'fixtures/saved_bird_attempt9.json').read_text())
        p=data['payload']
        lookup={r[0]:{'spec':p['specifications'][r[1]],'window':p['windows'][r[2]]['frames'],
            'actual':r[3],'reference_median':r[4],'coverage':r[8],'signers':r[9]} for r in p['rows']}
        accepted,checks=interpret_findings(data,{'payload':p,'lookup':lookup})
        self.assertEqual(len(checks),3)
        self.assertEqual(len(accepted),1)
        self.assertEqual(accepted[0]['feature'],'finger_extension')
        self.assertEqual(accepted[0]['finger'],'middle')

    def evidence(self):
        ref=hand_clip();ref[:,54:75]=hand_clip('right')[:,54:75]
        raw=hand_clip(extended=['thumb','index','middle','ring','pinky'])
        raw[:,54:75]=hand_clip('right',extended=['index'])[:,54:75]
        evidence=build_evidence(raw,4/3,evidence_for(ref,others=[ref.copy()]),['left','right'])
        findings=[]
        for side,finger in [('left',f) for f in ('thumb','index','middle','ring','pinky')]+[('right','index')]:
            findings.append({'feature':'finger_extension','hand':side,'finger':finger,
                'observed_state':'extended','expected_state':'curled','evidence_windows':[2,3],
                'instruction':f'Curl your {side} {finger} finger toward your palm.',
                'difference':'The finger is more extended during this section.'})
        return raw,ref,evidence,findings

    def test_complete_provider_response_and_overflow_are_preserved(self):
        _,_,evidence,findings=self.evidence()
        # A provider exceeding the requested six is reported, never silently cut.
        returned=findings+[copy.deepcopy(findings[0])]
        content=json.dumps({'outcome':'adjustment','findings':returned})
        decoded={'choices':[{'finish_reason':'stop','message':{'content':content}}],
            'usage':{'prompt_tokens':100,'completion_tokens':200,'total_tokens':300}}
        assessor=QwenLandmarkAssessor(api_key='test-key',base_url='https://workspace.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1')
        with patch.object(assessor,'_request_with_retry',return_value=(decoded,1)) as request:
            result=assessor.assess('test','default',[],[],evidence['payload'])
        self.assertEqual(result['findings'],returned)
        self.assertEqual(result['response_text'],content)
        self.assertEqual(result['provider_response'],decoded)
        self.assertEqual(result['returned_finding_count'],7)
        self.assertTrue(result['returned_over_requested_limit'])
        self.assertEqual(result['discarded_before_validation'],0)
        self.assertEqual(result['requested_finding_limit'],6)
        body=request.call_args.args[0].data
        self.assertLessEqual(len(body),65536)
        self.assertEqual(json.loads(body)['max_tokens'],4096)
        schema=assessor.output_schema()['properties']['findings']
        self.assertEqual(schema['maxItems'],6)
        self.assertNotIn('claims',schema['items']['properties'])
        self.assertIn('observed_action',schema['items']['properties'])

    def test_fourth_index_finding_survives_three_earlier_rejections(self):
        _,_,evidence,findings=self.evidence()
        bad=[{**copy.deepcopy(f),'evidence_windows':[999]} for f in findings[:3]]
        proposed=bad+[findings[1],findings[4],findings[5]]
        accepted,checks=interpret_findings({'findings':proposed},evidence)
        self.assertEqual(len(checks),6)
        self.assertEqual(len(accepted),2)
        self.assertTrue(any(f['finger']=='index' and f['proposal_index']==3 for f in accepted))
        self.assertTrue(any(set(f.get('fingers',[]))=={'index','pinky'} for f in accepted))
        self.assertEqual([c['status'] for c in checks[:3]],['not_established']*3)

    def test_distinct_same_finger_advice_is_not_silently_deduplicated(self):
        _,_,evidence,findings=self.evidence();first=findings[1]
        second={**copy.deepcopy(first),'instruction':'Bend your left index finger toward your palm.'}
        accepted,checks=interpret_findings({'findings':[first,second,copy.deepcopy(second)]},evidence)
        self.assertEqual(len(accepted),2)
        self.assertNotEqual(accepted[0]['id'],accepted[1]['id'])
        self.assertEqual(checks[2]['status'],'duplicate')
        self.assertEqual(checks[2]['accepted_id'],accepted[1]['id'])

    def test_all_six_valid_findings_are_accessible_after_assessment(self):
        raw,ref,evidence,findings=self.evidence()
        record={'raw':ref,'aspect':4/3,'description':describe(ref,4/3),'row':{'variant':'default','signer':'s1'}}
        catalog=object.__new__(LearningCatalog);catalog.reference_records=lambda _: [record]
        catalog.hand_policy=lambda *args:{'active_hands':['left','right']}
        catalog.component_calibration=lambda *args:{}
        catalog.vlm=SimpleNamespace(enabled=True,mode='text',provider='qwen_text',model='mock',
            assess=lambda *args,**kwargs:{'outcome':'adjustment','findings':copy.deepcopy(findings)})
        decision={'status':'ok','decision':{'state':'accepted','label':'test'},'active_interval':{'trim_start':0,'trim_end':len(raw)-1}}
        with patch('demo.learning.build_evidence',return_value=evidence):
            result=catalog.assess('test',decision,raw,4/3,{'timestamps':np.arange(len(raw))/30})
        self.assertEqual(len(result['findings']),2)
        self.assertEqual(result['adjustment_count'],6)
        self.assertTrue(any(set(f['focus']['fingers'])=={'thumb','index','middle','ring','pinky'}
            for f in result['findings']))
        self.assertEqual(result['initial_finding_limit'],len(result['findings']))
        self.assertEqual(result['review']['guide']['fingers'],result['focus']['fingers'])
        counts=result['analysis']['feedback_diagnostics']
        self.assertEqual(counts['returned'],6);self.assertEqual(counts['validated'],6)
        self.assertEqual(counts['accepted_proposals'],6);self.assertEqual(counts['rejected'],0)
        self.assertEqual(counts['initially_displayed'],2);self.assertEqual(counts['additional_available'],0)
        self.assertEqual(counts['discarded_before_validation'],0)

    @unittest.skipUnless((FIXTURES / 'saved_bird_attempt6.json').exists(), 'Local attempt fixture is not committed')
    def test_validated_posture_and_coordination_form_complete_adjustment(self):
        data,evidence=saved_bird();pair=data['findings'][0]
        fold={'feature':'finger_extension','hand':'right','finger':'middle','observed_state':'extended',
            'expected_state':'curled','evidence_windows':[0,1],
            'instruction':'Curl your right middle finger toward your palm.'}
        accepted,checks=interpret_findings({'findings':[fold,pair]},evidence)
        self.assertEqual(len(accepted),1)
        self.assertEqual(accepted[0]['feature'],'finger_coordination')
        self.assertIn('Curl your right middle finger',accepted[0]['instruction'])
        self.assertIn('index finger',accepted[0]['instruction'])
        self.assertEqual(checks[0]['status'],'grouped')
        self.assertEqual(accepted[0]['supporting_findings'][0]['proposal_index'],0)


if __name__=='__main__': unittest.main()
