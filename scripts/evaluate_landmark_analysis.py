"""Prepare text-only landmark evidence; --live explicitly enables one Qwen call per sign."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from demo.learning import LearningCatalog
from demo.landmark_analysis import build_evidence, interpret_findings, VERSION
from demo.vlm import QwenLandmarkAssessor


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live',action='store_true')
    parser.add_argument('--signs',nargs='+',default=['apple','dog','family'])
    parser.add_argument('--all-signs',action='store_true',help='Prepare every catalogue sign (API-free unless --live).')
    parser.add_argument('--summary-only',action='store_true',help='Omit the numerical payload from the saved report.')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/landmark_text_preparation.json')
    args=parser.parse_args()
    catalog=LearningCatalog()
    assessor=QwenLandmarkAssessor()
    if args.live and not assessor.enabled: parser.error('--live requires a configured Qwen key and Singapore endpoint. Confirm Free Quota Only in the console first.')
    report={'version':VERSION,'model':assessor.model,'live':args.live,'real_webcam_accuracy_verified':False,'controls':[]}
    labels=catalog.classes if args.all_signs else args.signs
    for label in labels:
        records=catalog.reference_records(label)
        if not records: continue
        held=records[0]; row=held['row']; raw=held['raw']
        pool=[r for r in records if r['row'].get('signer') != row.get('signer') and r['row'].get('variant') == row.get('variant')]
        hands=catalog.hand_policy(label,held).get('active_hands',('left','right'))
        numeric=catalog.numerical_evidence(raw,held['aspect'],{'fps':row.get('output_fps') or 30},
            {'trim_start':0,'trim_end':len(raw)-1},pool,hands)
        entry={'sign':label,'held_signer':row.get('signer')}; report['controls'].append(entry)
        try:
            evidence=build_evidence(raw,held['aspect'],numeric,hands)
            if not args.summary_only: entry['evidence']=evidence['payload']
            entry['temporal_components']=len(evidence['payload']['ranked_temporal_evidence'])
            entry['dense_traces']=len(evidence['payload']['traces'])
            entry['omitted_dense_traces']=evidence['payload']['omitted_dense_traces']
            sent=assessor.prepare_evidence(label,row.get('variant') or 'default',evidence['payload'])
            entry['transmission']=sent.get('transmission')
            prompt=assessor._prompt(label,row.get('variant') or 'default',[],[],sent)
            prompt+='\nJSON OUTPUT SCHEMA (use these exact keys and types):\n'+json.dumps(assessor.output_schema(),separators=(',',':'))
            request={'model':assessor.model,'messages':[{'role':'user','content':[{'type':'text','text':prompt}]}],
                'response_format':{'type':'json_object'},'enable_thinking':False,'stream':False,'temperature':.1,'max_tokens':assessor.output_token_limit}
            entry['request_bytes']=len(json.dumps(request).encode())
            entry['application_request_limit_bytes']=65536
            entry['output_token_limit']=assessor.output_token_limit
            entry['output_limit_policy']='application_cap'
            entry['within_budget']=entry['request_bytes']<=65536
            if not args.live:
                entry['status']='prepared_no_api_call'; continue
            start=time.monotonic()
            result=assessor.assess(label,row.get('variant') or 'default',[],[],evidence['payload'])
            accepted,checks=interpret_findings(result,evidence)
            entry.update(status='completed',result=result,consistency=checks,
                assessments_on_correct_reference=len(accepted),latency_seconds=time.monotonic()-start)
        except Exception as exc:
            entry.update(status='unavailable',reason=str(exc),diagnostics=getattr(exc,'diagnostics',{}))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps([{'sign':e['sign'],'request_bytes':e.get('request_bytes'),'application_request_limit_bytes':e.get('application_request_limit_bytes'),'status':e['status']} for e in report['controls']]))


if __name__=='__main__': main()
