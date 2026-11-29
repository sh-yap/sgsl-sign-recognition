"""Qwen text transport checks; no paid API requests."""
import json
import unittest
from io import BytesIO
from urllib.error import HTTPError
from unittest.mock import Mock, patch

from demo.vlm import QwenLandmarkAssessor, VLMUnavailable, teaching_assessor_from_env

ENDPOINT = 'https://workspace.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1'


class QwenTransportTests(unittest.TestCase):
    def assessor(self, **kwargs):
        return QwenLandmarkAssessor(api_key='secret-test', base_url=ENDPOINT, **kwargs)

    def test_text_only_request_and_json_response(self):
        response = {'choices': [{'finish_reason': 'stop', 'message': {
            'content': '{"outcome":"within_range","findings":[]}'}}],
            'usage': {'total_tokens': 42}}
        assessor = self.assessor()
        with patch.object(assessor, '_request_with_retry', return_value=(response, 1)) as call:
            result = assessor.assess('apple', 'default', [{'image': b'private'}],
                                     [{'image': b'private'}], {'specifications': [], 'traces': []})
        request = call.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.get_header('Authorization'), 'Bearer secret-test')
        self.assertEqual(payload['max_tokens'], 4096)
        self.assertFalse(payload['enable_thinking'])
        self.assertEqual(len(payload['messages'][0]['content']), 1)
        self.assertNotIn('image_url', request.data.decode())
        self.assertEqual(result['provider'], 'qwen_text')
        self.assertEqual(result['usage']['total_tokens'], 42)

    def test_invalid_endpoint_never_sends_key(self):
        for endpoint in ('', 'https://unrelated.example/compatible-mode/v1',
                         'https://workspace.cn-beijing.maas.aliyuncs.com/compatible-mode/v1'):
            with self.subTest(endpoint=endpoint), patch('demo.vlm.urlopen') as post:
                with self.assertRaises(VLMUnavailable):
                    QwenLandmarkAssessor(api_key='test', base_url=endpoint).assess(
                        'dog', 'default', [], [], {})
                post.assert_not_called()

    def test_invalid_paid_response_preserves_diagnostics_without_retry(self):
        assessor = self.assessor()
        response = {'choices': [{'finish_reason': 'stop', 'message': {'content': '{"findings":['}}],
                    'usage': {'total_tokens': 120}}
        with patch.object(assessor, '_request_with_retry', return_value=(response, 1)) as call:
            with self.assertRaises(VLMUnavailable) as error:
                assessor.assess('apple', 'default', [], [], {})
        self.assertEqual(call.call_count, 1)
        self.assertEqual(error.exception.diagnostics['usage']['total_tokens'], 120)
        self.assertIn('invalid_json', error.exception.diagnostics['parse_error'])

    def test_configuration_ignores_gemini_and_image_model(self):
        with patch.dict('os.environ', {'GEMINI_API_KEY': 'old', 'SGSL_QWEN_MODEL': 'qwen3-vl-plus',
                    'QWEN_API_KEY': 'test', 'QWEN_WORKSPACE_ID': 'workspace'}, clear=True):
            assessor = teaching_assessor_from_env()
        self.assertEqual(assessor.model, 'qwen3.8-flash')
        self.assertEqual(assessor.mode, 'text')
        self.assertIn('workspace.ap-southeast-1', assessor.base_url)

    def test_busy_response_retries_with_increasing_delays(self):
        clock = [0.]
        def delay(seconds):
            clock[0] += seconds
        busy = lambda: HTTPError(ENDPOINT, 503, 'busy', {},
                                 BytesIO(b'{"error":{"status":"UNAVAILABLE"}}'))
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b'{"choices":[]}'
        with patch('demo.vlm.monotonic', side_effect=lambda: clock[0]), \
                patch('demo.vlm.sleep', side_effect=delay) as sleeper, \
                patch('demo.vlm.urlopen', side_effect=[busy(), busy(), response]) as post:
            decoded, attempts = self.assessor()._request_with_retry(Mock())
        self.assertEqual((attempts, post.call_count), (3, 3))
        self.assertEqual([c.args[0] for c in sleeper.call_args_list], [2., 4.])
        self.assertEqual(decoded, {'choices': []})


if __name__ == '__main__':
    unittest.main()
