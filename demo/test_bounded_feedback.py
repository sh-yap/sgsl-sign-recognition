import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from demo.evidence_transport import compact_evidence
from demo.landmark_analysis import interpret_findings
from demo.vlm import QwenLandmarkAssessor

SAVED_ATTEMPT = Path(__file__).parent / 'fixtures' / 'saved_bird_attempt8.json'


def saved_attempt():
    data=json.loads((Path(__file__).parent/'fixtures/saved_bird_attempt8.json').read_text())
    p=data['payload']
    lookup={r[0]:{'spec':p['specifications'][r[1]],'window':p['windows'][r[2]]['frames'],
        'actual':r[3],'reference_median':r[4],'coverage':r[8],'signers':r[9]} for r in p['rows']}
    return data,{'payload':p,'lookup':lookup}


@unittest.skipUnless(SAVED_ATTEMPT.exists(), 'Local attempt fixtures are not committed')
class BoundedFeedbackTests(unittest.TestCase):
    def test_saved_attempt_retains_pair_and_natural_joint_instruction(self):
        data,evidence=saved_attempt()
        accepted,checks=interpret_findings(data,evidence)
        self.assertEqual(len(accepted),1)
        self.assertEqual(accepted[0]['feature'],'finger_coordination')
        self.assertEqual(accepted[0]['observed_finger'],'middle')
        self.assertEqual(accepted[0]['related_finger'],'index')
        self.assertIn('middle joints',accepted[0]['instruction'])
        self.assertEqual(checks[1]['status'],'grouped')
        self.assertEqual(accepted[0]['supporting_findings'][0]['finger'],'index')
        self.assertTrue(any('clip movement total' in note for note in checks[0]['evidence_resolution']))
        self.assertEqual(checks[2]['error_code'],'numerical_claim_invalid')

    def test_wrong_totals_and_wrong_named_fingers_are_still_rejected(self):
        data,evidence=saved_attempt()
        pair=copy.deepcopy(data['findings'][0]);pair['claims'][0]['value']=999
        self.assertFalse(interpret_findings({'findings':[pair]},evidence)[0])
        index=copy.deepcopy(data['findings'][1])
        index['instruction_clauses'][0]['text']='Extend your right middle finger.'
        self.assertFalse(interpret_findings({'findings':[index]},evidence)[0])
        index['instruction_clauses'][0]['text']='Curl your right index finger.'
        self.assertFalse(interpret_findings({'findings':[index]},evidence)[0])

    def test_bounded_input_keeps_every_component_window_and_trajectory(self):
        data,evidence=saved_attempt();p=evidence['payload'];before=copy.deepcopy(p)
        packed=compact_evidence(p)
        self.assertEqual(p,before)
        self.assertEqual(packed['specifications'],p['specifications'])
        aliases=packed['component_aliases']
        for original in p['rows']:
            sid=aliases.get(str(original[1]),original[1])
            target=next(r for r in packed['rows'] if r[0]==sid and r[1]==original[2])
            self.assertEqual(target[2:],[original[i] for i in [3,4,5,6,8,9]])
        represented={t['specification'] for t in packed['traces']}|{int(k) for k in aliases}
        self.assertEqual(represented,{t['specification'] for t in p['traces']})
        self.assertEqual(packed['coordination_comparisons'],p['coordination_comparisons'])
        self.assertEqual(packed['windows'],p['windows'])
        self.assertLess(len(json.dumps(packed)),len(json.dumps(p))*.4)
        assessor=QwenLandmarkAssessor(api_key='test',base_url='https://workspace.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1')
        response={'choices':[{'finish_reason':'stop','message':{'content':'{"outcome":"within_range","findings":[]}'}}]}
        with patch.object(assessor,'_request_with_retry',return_value=(response,1)) as request:
            result=assessor.assess('bird','default',[],[],p)
        body=request.call_args.args[0].data
        self.assertLessEqual(len(body),65536)
        self.assertEqual(json.loads(body)['max_tokens'],4096)
        self.assertEqual(result['output_token_limit'],4096)
        self.assertEqual(result['output_limit_policy'],'application_cap')
        self.assertTrue(result['input_transmission']['all_components_retained'])


if __name__=='__main__': unittest.main()
