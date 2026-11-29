"""Qwen landmark-text assessment for Learning feedback.

Recognition and similarity remain local. Only compact landmark evidence is sent.
"""

import json
import os
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.parse import urlparse

VLM_VERSION = 'landmark_text_v7'
MAX_TEXT_FINDINGS = 6
MAX_OUTPUT_TOKENS = 4096


class VLMUnavailable(RuntimeError):
    def __init__(self, message, attempts=0, retryable=False, diagnostics=None):
        super().__init__(message)
        self.attempts = attempts
        self.retryable = retryable
        self.diagnostics = diagnostics or {}


def _usage(decoded):
    value = decoded.get('usage') if isinstance(decoded, dict) else None
    return {k: v for k, v in (value.items() if isinstance(value, dict) else [])
            if k in ('prompt_tokens', 'completion_tokens', 'total_tokens') and type(v) is int and v >= 0}


def _parse_teaching_response(content):
    """Accept harmless JSON wrappers, never complete or repair truncated findings."""
    if isinstance(content, list):
        content = ''.join(p.get('text', '') for p in content if isinstance(p, dict) and isinstance(p.get('text'), str))
    if not isinstance(content, str) or not content.strip():
        raise ValueError('empty_content')
    text = content.strip().lstrip('\ufeff')
    if text.startswith('```') and text.endswith('```'):
        text = text.split('\n', 1)[-1].rsplit('```', 1)[0].strip()
    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f'invalid_json: {exc.msg} at line {exc.lineno}, column {exc.colno}') from None
    if not isinstance(result, dict) or not isinstance(result.get('findings'), list):
        raise ValueError('invalid_schema: expected an object containing a findings array')
    outcome = result.get('outcome')
    if outcome is None:
        outcome = 'adjustment' if result['findings'] else 'tracking_unclear'
    if outcome not in ('adjustment', 'within_range', 'tracking_unclear', 'reviewed'):
        raise ValueError('invalid_schema: unsupported outcome')
    return {**result, 'outcome': outcome, 'findings': result['findings']}


def _schema():
    return {
        'type': 'OBJECT',
        'properties': {
            'inspection_summary': {'type': 'ARRAY', 'maxItems': 6, 'items': {'type': 'OBJECT', 'properties': {
                'hand': {'type': 'STRING'}, 'component': {'type': 'STRING'},
                'status': {'type': 'STRING', 'enum': ['examined', 'unclear', 'not_visible']}},
                'required': ['hand', 'component', 'status']}},
            'outcome': {'type': 'STRING', 'enum': ['adjustment', 'within_range', 'tracking_unclear']},
            'findings': {
                'type': 'ARRAY', 'maxItems': MAX_TEXT_FINDINGS,
                'items': {'type': 'OBJECT', 'properties': {
                    'hand': {'type': 'STRING'},
                    'finger': {'type': 'STRING'},
                    'related_finger': {'type': 'STRING', 'enum': ['', 'thumb', 'index', 'middle', 'ring', 'pinky']},
                    'feature': {'type': 'STRING', 'enum': ['finger_extension', 'finger_spacing', 'thumb_contact',
                                                           'hand_location', 'movement_direction', 'movement_extent']},
                    'observed_state': {'type': 'STRING', 'enum': ['extended', 'curled', 'spread', 'together',
                        'separated', 'touching', 'too_high', 'too_low', 'too_left', 'too_right',
                        'too_short', 'too_long', 'left', 'right', 'up', 'down', 'reversed', 'different']},
                    'expected_state': {'type': 'STRING', 'enum': ['curled', 'extended', 'together', 'spread',
                        'touching', 'separated', 'lower', 'higher', 'right', 'left', 'larger', 'smaller',
                        'up', 'down', 'reference_direction']},
                    'learner_frame_ids': {'type': 'ARRAY', 'items': {'type': 'INTEGER'}},
                    'reference_frame_ids': {'type': 'ARRAY', 'items': {'type': 'INTEGER'}},
                    'difference': {'type': 'STRING'},
                    'instruction': {'type': 'STRING'},
                    'assessable': {'type': 'BOOLEAN'},
                }, 'required': ['hand', 'finger', 'feature', 'observed_state', 'expected_state', 'learner_frame_ids',
                                'reference_frame_ids', 'difference', 'instruction',
                                'assessable']}
            }
        },
        'required': ['outcome', 'findings']
    }


class _QwenClient:
    """Bounded REST transport for the Singapore Qwen endpoint."""
    provider = 'qwen_text'
    display_name = 'Qwen'

    @property
    def enabled(self):
        return bool(self.api_key)

    def _request_with_retry(self, request, progress=None):
        deadline = monotonic() + self.timeout
        attempts, last_error = 0, f'{self.display_name} review timed out.'
        retryable = True
        while attempts < 4 and monotonic() < deadline:
            attempts += 1
            if progress:
                progress({'status': 'reviewing', 'attempt': attempts,
                          'message': f'{self.display_name} is reviewing your attempt.'})
            retry_after = 0.
            try:
                with urlopen(request, timeout=min(25., max(.1, deadline - monotonic()))) as response:
                    decoded = json.loads(response.read().decode('utf-8'))
                if monotonic() > deadline:
                    break
                return decoded, attempts
            except HTTPError as exc:
                retryable = exc.code in (429, 500, 502, 503, 504)
                try:
                    retry_after = max(0., float((exc.headers or {}).get('Retry-After', 0)))
                except (TypeError, ValueError):
                    retry_after = 0.
                try:
                    error = json.loads(exc.read().decode('utf-8')).get('error', {})
                    status = str(error.get('status') or error.get('code') or error.get('type') or 'request_failed')
                    message = str(error.get('message', '')).replace(self.api_key, '[redacted]')[:300]
                except (AttributeError, TypeError, ValueError, OSError):
                    status, message = 'request_failed', ''
                last_error = f'{self.display_name} request failed (HTTP {exc.code}, {status}). {message or "Check API access and quota."}'
            except (URLError, TimeoutError, OSError):
                retryable = True
                last_error = f'{self.display_name} could not complete the review. Check connectivity or try again shortly.'
            except (ValueError, UnicodeDecodeError):
                retryable = False
                last_error = f'{self.display_name} returned an invalid response.'
            delay = max(float(2 ** attempts), retry_after)
            if not retryable or attempts >= 4 or deadline - monotonic() <= delay + .1:
                break
            if progress:
                progress({'status': 'retrying', 'attempt': attempts, 'next_attempt': attempts + 1,
                          'retry_in_seconds': round(delay, 1),
                          'message': f'{self.display_name} is busy—retrying in {delay:g} seconds (attempt {attempts + 1} of 4)…'})
            sleep(delay)
        raise VLMUnavailable(last_error, attempts=attempts, retryable=retryable)

    def __init__(self, api_key=None, model=None, timeout=None, base_url=None):
        self.api_key = api_key if api_key is not None else (
            os.environ.get('QWEN_API_KEY') or os.environ.get('DASHSCOPE_API_KEY', ''))
        self.model = model or os.environ.get('SGSL_QWEN_TEXT_MODEL') or 'qwen3.8-flash'
        self.timeout = min(90., max(1., float(timeout or os.environ.get('SGSL_VLM_TIMEOUT_SECONDS', '60'))))
        workspace = os.environ.get('QWEN_WORKSPACE_ID', '').strip()
        self.base_url = (base_url or os.environ.get('QWEN_BASE_URL') or
                         (f'https://{workspace}.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1'
                          if workspace else '')).strip().rstrip('/')

    def assess(self, sign, variant, learner_frames, reference_frames, measurements, progress=None):
        if not self.enabled:
            raise VLMUnavailable('QWEN_API_KEY (or DASHSCOPE_API_KEY) is not configured.')
        parsed = urlparse(self.base_url)
        host = parsed.hostname or ''
        if (parsed.scheme != 'https' or parsed.username or parsed.password or parsed.query or parsed.fragment or
                parsed.port not in (None, 443) or
                not (host.endswith('.ap-southeast-1.maas.aliyuncs.com') or host == 'dashscope-intl.aliyuncs.com') or
                parsed.path != '/compatible-mode/v1'):
            raise VLMUnavailable('Set QWEN_BASE_URL to the Singapore OpenAI-compatible base URL shown in Model Studio, '
                                 'or set QWEN_WORKSPACE_ID. The key and endpoint must belong to the same region and workspace.')
        prompt = self._prompt(sign, variant, learner_frames, reference_frames, measurements)
        prompt += '\nJSON OUTPUT SCHEMA (use these exact keys and types):\n' + json.dumps(self.output_schema(), separators=(',', ':'))
        content = [{'type': 'text', 'text': prompt}]
        payload = {'model': self.model, 'messages': [{'role': 'user', 'content': content}],
                   'response_format': {'type': 'json_object'}, 'enable_thinking': False,
                   'stream': False, 'temperature': .1}
        output_limit = getattr(self, 'output_token_limit', MAX_OUTPUT_TOKENS)
        if output_limit is not None:
            payload['max_tokens'] = output_limit
        from demo.evidence_transport import REQUEST_LIMIT_BYTES
        if len(json.dumps(payload).encode('utf-8')) > REQUEST_LIMIT_BYTES:
            raise VLMUnavailable('Complete analysis request exceeds 64 KiB; no API call was made.')
        request = Request(self.base_url + '/chat/completions', data=json.dumps(payload).encode('utf-8'),
                          headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {self.api_key}'}, method='POST')
        started = monotonic()
        decoded, attempts = self._request_with_retry(request, progress)
        diagnostics = {'response_received': True, 'usage': _usage(decoded),
                       'output_token_limit': output_limit,
                       'output_limit_policy': 'provider_default' if output_limit is None else 'application_cap',
                       'latency_ms': round((monotonic() - started) * 1000, 1)}
        try:
            if not isinstance(decoded, dict) or not isinstance(decoded.get('choices'), list) or not decoded['choices']:
                raise ValueError('missing_choice: provider returned no completion')
            choice = decoded['choices'][0]
            finish = choice.get('finish_reason')
            diagnostics['finish_reason'] = str(finish)[:80] if finish is not None else None
            message = choice.get('message') or {}
            content = message.get('content')
            # Keep generated text for inspection in this response only; no media,
            # request headers, credentials or automatic paid repair requests.
            preview = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            diagnostics['response_text'] = preview.replace(self.api_key, '[redacted]')
            diagnostics['provider_response'] = json.loads(json.dumps(decoded,ensure_ascii=False).replace(self.api_key,'[redacted]'))
            if finish not in ('stop', None):
                raise ValueError('output_truncated: output reached its token limit' if finish == 'length'
                                 else f'completion_stopped: finish_reason={finish}')
            if message.get('refusal'):
                raise ValueError('provider_refusal: no teaching review returned')
            result = _parse_teaching_response(content)
            return {'version': VLM_VERSION, 'provider': self.provider, 'provider_name': self.display_name,
                    'model': self.model, 'latency_ms': diagnostics['latency_ms'],
                    'attempts': attempts, 'outcome': result['outcome'], 'findings': result['findings'],
                    'inspection_summary': result.get('inspection_summary', []),
                    'usage': diagnostics['usage'], 'finish_reason': finish, 'response_received': True,
                    'output_token_limit': output_limit,
                    'output_limit_policy': diagnostics['output_limit_policy'],
                    'response_text':diagnostics['response_text'],'provider_response':diagnostics['provider_response'],
                    'returned_finding_count':len(result['findings']),
                    'requested_finding_limit':self.requested_finding_limit,
                    'returned_over_requested_limit':len(result['findings'])>self.requested_finding_limit,
                    'discarded_before_validation':0}
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            detail = str(exc).replace(self.api_key, '[redacted]')[:240]
            diagnostics['parse_error'] = detail
            raise VLMUnavailable(f'Qwen response could not be used: {detail}. No automatic retry was made.',
                                 attempts=attempts, diagnostics=diagnostics) from None

class QwenLandmarkAssessor(_QwenClient):
    """Review aligned landmark trajectories with Qwen text output."""
    output_token_limit = MAX_OUTPUT_TOKENS
    requested_finding_limit = MAX_TEXT_FINDINGS
    mode = 'text'
    provider = 'qwen_text'
    display_name = 'Qwen'

    def output_schema(self):
        schema = _schema()
        schema['properties']['findings']['maxItems']=MAX_TEXT_FINDINGS
        item = schema['properties']['findings']['items']
        item['properties']['observed_action']={'type':'STRING','maxLength':100}
        item['properties']['intended_action']={'type':'STRING','maxLength':100}
        item['properties']['joint_focus']={'type':'STRING','enum':['whole','base','middle','end']}
        for key in ('learner_frame_ids', 'reference_frame_ids', 'assessable'):
            item['properties'].pop(key, None)
            item['required'].remove(key)
        item['properties']['evidence_windows'] = {'type': 'ARRAY', 'maxItems': 4, 'items': {'type': 'INTEGER'}}
        item['required'].append('evidence_windows')
        item['properties']['feature']['enum'].append('finger_coordination')
        item['properties']['observed_state']['enum'].append('wrong_partner')
        item['properties']['expected_state']['enum'].append('use_reference_partner')
        item['properties']['observed_finger'] = {'type':'STRING','enum':['','index','middle','ring','pinky']}
        item['properties']['instruction_clauses'] = {'type':'ARRAY','maxItems':2,'items':{
            'type':'OBJECT','properties':{'text':{'type':'STRING'},
                'evidence_windows':{'type':'ARRAY','items':{'type':'INTEGER'}},
                'targets':{'type':'ARRAY','items':{'type':'OBJECT','properties':{
                    'hand':{'type':'STRING'},'finger':{'type':'STRING'},'state':{'type':'STRING'}},
                    'required':['hand','finger','state']}}},'required':['text','evidence_windows','targets']}}
        item['required'].append('instruction_clauses')
        return schema

    def __init__(self, **kwargs):
        kwargs.setdefault('model', os.environ.get('SGSL_QWEN_TEXT_MODEL') or 'qwen3.8-flash')
        super().__init__(**kwargs)

    @staticmethod
    def _prompt(sign, variant, learner_frames, reference_frames, measurements):
        from demo.evidence_transport import compact_evidence
        measurements=compact_evidence(measurements)
        return f'''You are a Singapore Sign Language educator analysing numerical landmark evidence.
The recognizer accepted {sign}, variant {variant}. Do not reclassify the sign or use a dictionary handshape.
Analyse ALL supplied fingers and movement components, not a predefined error list. No images are provided.
This evidence preserves sequences: ranked_temporal_evidence uses ranking_columns for strength and persistence;
coordination_events retains original-time learner events and per-signer reference event summaries.
traces give learner and aligned reference trajectories on a common phase grid. Missing points break motion.
component_aliases encodes identical gap components once; resolve an alias to its canonical specification.
reference_events use reference_event_columns (counts, coverage, gap range, TOTAL excursion per signer).
Learner individual events use event_columns. Clip action excursion is total travel, NOT a window gap.
Citation windows are summaries alongside aligned trajectories and original-time motion events.
Use the ranking to inspect strong sustained differences first, without ignoring any finger.
Check thumb, index, middle, ring and little finger independently for each tracked hand during
the signing interval. If several fingers show the same supported posture error, return a
separate finding for EACH affected finger. For example, four bent fingers that should stay
straight require four findings. Do not stop after the highest-ranked finger or replace an
unexamined finger with a guess. The server will combine compatible findings for teaching.
Before selecting feedback, compare the intended action with the learner's action, including BOTH hands
and which parts perform the movement. For the main finding give brief observed_action and intended_action.
Prioritize a supported action/partner substitution over several symptoms of that same substitution.
Group related observations into a complete adjustment: state what to stop/change and what to do instead.
Use finger_coordination when BOTH paired trajectories support it; never infer the partner from proximity alone.
Do not invent a substitution when only a posture difference is supported. Report that limited difference honestly.
For finger_extension values are tip/wrist distance, tip/MCP distance, mean PIP/DIP angle, BASE, PIP, DIP angles.
Thumb joint labels are CMC, MCP, IP instead. Base movement is not the same as curling middle/end joints.
A static small thumb gap does NOT establish the active pair: inspect opening/closing events and trajectories.
Never select a partner by the largest gap excursion. finger_motion describes EACH finger's own joint
changes and palm-relative movement; pair_pattern_comparisons compares all partner candidates with references.
pattern_columns describes those scores: lower means closer pattern, not a diagnosed active partner.
A stationary partner can be correct. Use joint motion, posture AND aperture together; mixed evidence is uncertain.
finger_direction_evidence uses direction_columns and direction_policy. Positive means learner STRAIGHTER,
so curling moves toward the reference; negative means learner MORE BENT, so straightening moves toward it.
Do not reverse that direction. joint_focus can identify a specific joint internally when joints differ.
For wrong-pair action return finger_coordination, finger=thumb, related_finger=intended partner,
observed_finger=learner partner, observed_state=wrong_partner, expected_state=use_reference_partner.
The intended and observed partners must be DIFFERENT; index-to-index is not a substitution.
Before returning a finding, check its selected windows and joint_focus against the actual joint differences.
If they do not support the proposed direction, omit that finding; do not guess another direction or partner.
Return evidence_windows using the IDs in windows (0-7), NOT specification indexes or row IDs.
The server retrieves the finding's component/hand/finger measurements for those windows.
For coordination the server retrieves BOTH named thumb partners automatically; compare original event counts
so DTW cannot hide missing repetitions. Never invent a physical-contact or active-pair diagnosis from proximity alone.
Treat left and right hands separately. For a two-handed sign, return separate findings per affected hand;
do not combine both hands into one single-hand finding. Do not assume that the active hand is right.
Do not treat uncertain approach/return phases as a required handshape.
Each instruction must include instruction_clauses: an array of {{text, evidence_windows, targets}}.
The first clause describes the main action. Extra clauses must enumerate hand/finger/state for every
additional target and cite their own evidence. Never say other/rest/all fingers without enumerated targets.
Instruction is the complete learner-facing correction. A shorter cited primary clause may omit the
observed partner, but must agree with the complete instruction; never reverse either partner.
Do not add a requirement such as keeping fingers extended unless their base and end joints support it.
Keep your natural educator prose; every separate requirement must have evidence. Avoid unsupported qualifiers.
Keep the primary clause to its named action; put other-finger requirements in separate evidenced clauses.
Identify zero to SIX compact meaningful persistent differences, allowing natural variation. Six is a maximum,
not a quota. Do not fill slots with weak or duplicate diagnoses. Complete primary corrections come first.
Ranges are advisory, not a hard veto. Consider actual reference examples, median, variation and tracking.
Missing values are unknown. Larger finger angles generally indicate straighter joints. Distances alone
do not prove curl. Do not infer physical contact, pressure, depth, palm rotation or grammatical correctness.
Return JSON: outcome adjustment/within_range/tracking_unclear; findings array (at most 6).
Each finding: feature, hand, finger (empty for non-finger), related_finger (empty if unused),
observed_state, expected_state, evidence_windows (existing window IDs), difference (under 140 characters),
instruction (direct educator advice under 160 characters). Do not output frame IDs or invent measurements.
Speak like a teacher: explain the problem and what to do in everyday words. Use curl, fold, straighten,
raise or lower, with the correct hand/finger. Do not put PIP/DIP/MCP, angles, base knuckle or joint labels
in learner instructions; technical focus belongs only in joint_focus. Do not grade approach/return poses.
Allowed pairs: finger_extension extended->curled or curled->extended; finger_spacing spread->together
or together->spread; thumb_contact separated->touching or touching->separated (proximity only);
hand_location too_high->lower, too_low->higher, too_left->right, too_right->left;
movement_extent too_short->larger, too_long->smaller; movement_direction different/reversed->up/down/left/right/reference_direction.
Instruction must name the same anatomical hand/finger and adjustment. Use body-relative wording for horizontal
positions. Do not mention models, prompts, landmarks or reference examples in the instruction.
No preamble, markdown, confidence or long reasoning. Use qualitative findings/instructions, at most two short
instruction clauses per finding. Do not quote measurements, counts, claims or comparisons; those stay local.
EVIDENCE:
{json.dumps(measurements, separators=(',', ':'), allow_nan=False)}'''

    def assess(self, sign, variant, learner_frames, reference_frames, measurements, progress=None):
        from demo.landmark_analysis import VERSION
        packed=self.prepare_evidence(sign,variant,measurements)
        result = super().assess(sign, variant, [], [], packed, progress)
        from demo.feedback_contract import CONTRACT
        result.update(version=VERSION, mode='text',citation_contract=CONTRACT,
            sent_evidence=packed,input_transmission=packed.get('transmission'))
        return result

    def prepare_evidence(self,sign,variant,measurements):
        from demo.evidence_transport import compact_evidence, REQUEST_LIMIT_BYTES
        for samples in (16,12,8,6):
            packed=compact_evidence(measurements,samples)
            prompt=self._prompt(sign,variant,[],[],packed)+'\nJSON OUTPUT SCHEMA (use these exact keys and types):\n'+json.dumps(self.output_schema(),separators=(',',':'))
            body={'model':self.model,'messages':[{'role':'user','content':[{'type':'text','text':prompt}]}],
                'response_format':{'type':'json_object'},'enable_thinking':False,'stream':False,
                'temperature':.1,'max_tokens':self.output_token_limit}
            if len(json.dumps(body).encode('utf-8'))<=REQUEST_LIMIT_BYTES:
                return packed
        raise VLMUnavailable('Analysis evidence exceeds 64 KiB after compacting repeated detail; no API call was made.')


def teaching_assessor_from_env():
    """Use Qwen landmark text; missing credentials leave corrections unavailable."""
    return QwenLandmarkAssessor()
