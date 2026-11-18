"""Always-on studio UX, transport backpressure and language navigation."""
import copy
import os
import unittest
from playwright.sync_api import sync_playwright
import demo.test_v3_browser as camera_fixture

URL=os.environ.get('SGSL_DEMO_URL','http://127.0.0.1:8012')


class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime=sync_playwright().start();cls.browser=cls.runtime.chromium.launch()

    @classmethod
    def tearDownClass(cls):cls.browser.close();cls.runtime.stop()

    def setUp(self):
        self.page=self.browser.new_page(viewport={'width':1440,'height':1000})
        self.errors=[];self.page.on('pageerror',lambda e:self.errors.append(str(e)))
        self.models=self.page.request.get(URL+'/api/models').json()

    def tearDown(self):self.page.close();self.assertEqual(self.errors,[])

    def ready_models(self):
        models=copy.deepcopy(self.models)
        models['sgsl']={'ready':True,'language':'sgsl','pipeline':'v3','classes':models['asl']['classes'],
                       'model_name':'ft2_hand_dropout','view_regime':'all_views','fold':1,'seeds':[42],
                       'model_count':1,'seed':42,'test_top1':.7,'test_clips':108,
                       'acceptance_policy':models['sgsl'].get('acceptance_policy')}
        self.page.route('**/api/models',lambda route:route.fulfill(json=models))

    def fake_camera(self):camera_fixture.V3BrowserTests.fake_camera_and_tracker(self)

    def delayed_socket(self):
        # Controlled acknowledgements test a slow server and late responses.
        self.page.add_init_script("""window.testSockets=[];window.WebSocket=class {
          static OPEN=1;
          constructor(url){this.readyState=1;this.language=new URL(url).searchParams.get('language');this.sent=[];testSockets.push(this);
            queueMicrotask(()=>this.emit({type:'ready',language:this.language,input:this.language==='sgsl'?'jpeg':'landmarks'}));}
          send(message){this.sent.push(message);}
          emit(data){this.onmessage?.({data:JSON.stringify(data)});}
          predict(label='apple',state='accepted',reason=state){this.emit({type:'prediction',language:this.language,status:'ok',frame_processing_ms:20,
            decision:{state,reason,label:state==='accepted'?label:null,stable_count:state==='accepted'?3:1,required_updates:3},
            quality:{frames:32},top3:[{label,score:.8},{label:'dog',score:.1},{label:'bird',score:.05}]});}
          close(){this.readyState=3;this.closed=true;}
        };""")

    def test_sgsl_default_and_other_language_menu_only_lists_asl(self):
        page=self.page;page.goto(URL)
        self.assertEqual(page.locator('#language').input_value(),'sgsl')
        self.assertTrue(page.locator('#other-languages').is_hidden())
        self.assertEqual(page.locator('#explore-sgsl').get_attribute('aria-pressed'),'true')
        page.locator('#explore-other').click()
        self.assertTrue(page.locator('#other-languages').is_visible())
        self.assertEqual(page.locator('#other-language option').count(),1)
        self.assertEqual(page.locator('#other-language').input_value(),'asl')
        self.assertEqual(page.locator('#language').input_value(),'asl')
        self.assertNotIn('Compare languages',page.locator('body').inner_text())
        self.assertEqual(page.locator('.sign-chip').count(),35)
        page.locator('#sign-search').fill('app');self.assertEqual(page.locator('.sign-chip:visible').count(),2)
        self.assertEqual(page.locator('#vocabulary .sign-chip:visible').all_text_contents(), ['Apple', 'Appointment'])
        self.assertEqual(page.locator('#vocabulary button').count(), 0)
        page.locator('#explore-sgsl').click();self.assertEqual(page.locator('#language').input_value(),'sgsl')
        for width in (360,390,768,1024,1440):
            page.set_viewport_size({'width':width,'height':900})
            self.assertFalse(page.evaluate('document.documentElement.scrollWidth>innerWidth'),str(width))

    def test_live_continues_past_old_limit_without_recording_or_queueing(self):
        self.ready_models();self.fake_camera();self.delayed_socket();page=self.page
        page.goto(URL);page.locator('#start').click()
        page.wait_for_function('testSockets[0]?.sent.length===1')
        page.wait_for_timeout(1100)
        self.assertEqual(page.evaluate('testSockets[0].sent.length'),1)
        page.locator('#explore-sgsl').click()
        self.assertEqual(page.evaluate('testSockets.length'),1)
        for index in range(6):
            page.evaluate("testSockets[0].predict('apple')")
            page.wait_for_function('(count)=>testSockets[0].sent.length===count',arg=index+2)
            page.wait_for_timeout(1000)
        self.assertEqual(page.evaluate('window.recordings'),0)
        self.assertEqual(page.locator('#top-label').inner_text(),'Apple')
        self.assertEqual(page.locator('#history-list li').count(),1)
        self.assertEqual(page.locator('#session-state').inner_text(),'Live recognition')
        self.assertTrue(page.locator('#buffer').is_hidden())
        self.assertTrue(page.locator('#capture-banner').is_hidden())
        self.assertNotIn('Gesture too long',page.locator('body').inner_text())
        self.assertNotIn('/ 3 s',page.locator('#buffer-value').inner_text())
        for _ in range(2):
            page.evaluate("testSockets[0].predict('yes')");page.wait_for_timeout(150)
        self.assertEqual(page.locator('#top-label').inner_text(),'Yes')
        self.assertEqual(page.locator('#history-list li').count(),2)

    def test_pause_resume_and_language_switch_keep_camera_on(self):
        self.ready_models();self.fake_camera();self.delayed_socket();page=self.page
        page.goto(URL);page.locator('#start').click();page.wait_for_function('testSockets[0]?.sent.length===1')
        page.evaluate('testSockets[0].predict()');page.wait_for_timeout(100)
        page.locator('#cancel').click()
        self.assertEqual(page.locator('#capture-mode').input_value(),'live')
        self.assertEqual(page.locator('#cancel').inner_text(),'Resume live')
        self.assertTrue(page.evaluate('testSockets[0].closed'))
        self.assertTrue(page.evaluate("testStream.getTracks().every(t=>t.readyState==='live')"))
        page.locator('#cancel').click();page.wait_for_function('testSockets.length===2&&testSockets[1].sent.length===1')
        page.locator('#explore-other').click();page.wait_for_function('testSockets.length===3&&testSockets[2].sent.length>=1')
        self.assertTrue(page.evaluate('testSockets[1].closed'))
        self.assertEqual(page.evaluate('testSockets[2].language'),'asl')
        page.evaluate("testSockets[1].predict('apple');testSockets[2].predict('yes')")
        page.wait_for_function("document.getElementById('top-label').textContent==='Yes'")
        self.assertEqual(page.locator('#result-language').inner_text(),'ASL MODEL')
        page.locator('#stop').click()
        self.assertTrue(page.evaluate('testSockets[2].closed'))
        self.assertTrue(page.evaluate("testStream.getTracks().every(t=>t.readyState==='ended')"))
        self.assertEqual(page.evaluate('window.recordings'),0)

    def test_manual_capture_sends_landmarks_and_adds_a_prediction_to_history(self):
        self.ready_models();self.fake_camera();page=self.page;payloads=[]
        page.route('**/api/predict/asl',lambda route:(payloads.append(route.request.post_data_json),route.fulfill(json={
            'language':'asl','status':'ok','decision':{'state':'accepted','label':'yes'},'quality':{'frames':35},'top3':[{'label':'yes','score':.8},{'label':'no','score':.1},{'label':'apple','score':.05}]})))
        page.goto(URL);page.locator('#explore-other').click();page.locator('#mode-manual').check()
        page.locator('#start').click();page.locator('#capture').click()
        page.wait_for_function("document.getElementById('top-label').textContent==='Yes'",timeout=15000)
        self.assertEqual(len(payloads),1)
        self.assertEqual(set(payloads[0]),{'feature_version','landmark_stage','frames'})
        self.assertEqual(page.evaluate('window.recordings'),1)
        self.assertIn('Yes',page.locator('#history-list').inner_text())
        page.locator('#clear-history').click();self.assertEqual(page.locator('#history-list li').count(),0)
        page.reload();self.assertEqual(page.locator('#history-list li').count(),0)

    def test_unknown_and_stabilizing_clear_word_scores_and_do_not_enter_history(self):
        self.ready_models();self.fake_camera();self.delayed_socket();page=self.page
        page.goto(URL);page.locator('#start').click();page.wait_for_function('testSockets[0]?.sent.length===1')
        page.evaluate("testSockets[0].predict('apple','unknown','low_score')")
        self.assertEqual(page.locator('#top-label').inner_text(),'Unknown')
        self.assertEqual(page.locator('.score-row').count(),0)
        self.assertEqual(page.locator('#history-list li').count(),0)
        page.evaluate("""testSockets[0].emit({type:'prediction',language:'sgsl',status:'ok',frame_processing_ms:20,
          decision:{state:'unknown',reason:'low_score',score:.42,label:null},
          top3:[{label:'apple',score:.42},{label:'dog',score:.2},{label:'bird',score:.1}]})""")
        self.assertIn('42.0%',page.locator('#prediction-note').inner_text())
        self.assertIn('50%',page.locator('#prediction-note').inner_text())
        page.evaluate("""testSockets[0].emit({type:'prediction',language:'sgsl',status:'ok',frame_processing_ms:20,
          decision:{state:'unknown',reason:'ambiguous',margin:.15,label:null},
          top3:[{label:'apple',score:.55},{label:'dog',score:.4},{label:'bird',score:.03}]})""")
        self.assertIn('15.0',page.locator('#prediction-note').inner_text())
        self.assertIn('20-point',page.locator('#prediction-note').inner_text())
        page.evaluate("testSockets[0].predict('apple','stabilizing')")
        self.assertEqual(page.locator('#top-label').inner_text(),'Reading your sign…')
        self.assertEqual(page.locator('#history-list li').count(),0)
        page.evaluate("testSockets[0].predict('apple')")
        self.assertEqual(page.locator('#top-label').inner_text(),'Apple')
        self.assertEqual(page.locator('.score-row').count(),3)
        self.assertEqual(page.locator('.sign-chip.active').count(),1)
        self.assertEqual(page.locator('#history-list li').count(),1)
        page.evaluate("testSockets[0].predict('apple','unknown','ambiguous')")
        self.assertEqual(page.locator('#top-label').inner_text(),'Unknown')
        self.assertEqual(page.locator('.score-row').count(),0)
        self.assertEqual(page.locator('.sign-chip.active').count(),0)
        self.assertEqual(page.locator('#history-list li').count(),1)
        self.assertTrue(page.evaluate("testStream.getTracks().every(t=>t.readyState==='live')"))
        # A response without the decision contract cannot silently bypass rejection.
        page.evaluate("testSockets[0].emit({type:'prediction',language:'sgsl',status:'ok',frame_processing_ms:20,top3:[{label:'dog',score:.99}]})")
        self.assertEqual(page.locator('#top-label').inner_text(),'Unknown')


    def test_learning_visual_review_failure_is_visible_without_generic_advice(self):
        self.ready_models(); self.fake_camera(); self.delayed_socket(); page = self.page
        page.route('**/api/learning/catalog', lambda route: route.fulfill(json={
            'ready': True, 'countdown_seconds': 0, 'capture_seconds': 5,
            'signs': [{'label': 'dog', 'comparison_available': True, 'video_url': None}]}))
        page.route('**/api/learning/assess/dog', lambda route: route.fulfill(json={
            'state': 'assessed', 'target': 'dog', 'outcome': 'assessment_limited',
            'focus': None, 'feedback_source': 'unavailable',
            'vlm_assessment': {'status': 'unavailable', 'reason': 'output_truncated', 'provider_name': 'Qwen',
                               'response_received': True, 'finish_reason': 'length',
                               'usage': {'prompt_tokens': 20000, 'completion_tokens': 4096, 'total_tokens': 24096},
                               'response_text': '{unverified output'},
            'similarity': dict.fromkeys(('overall', 'movement', 'location', 'handshape'), .7),
            'bands': dict.fromkeys(('overall', 'movement', 'location', 'handshape'), 'partial')}))
        page.goto(URL)
        page.get_by_role('tab', name='Learning').click()
        page.locator('#learning-sign').select_option('dog')
        page.locator('#learning-start').click()
        page.locator('#learning-record').click()
        page.locator('#learning-finish').click()
        page.get_by_text('Your attempt at Dog', exact=True).wait_for()
        self.assertIn('Qwen responded, but its answer could not be used', page.locator('#learning-review-source').inner_text())
        self.assertIn('Finish reason: length', page.locator('#learning-review-diagnostics-text').text_content())
        self.assertIn('24096', page.locator('#learning-review-diagnostics-text').text_content())
        self.assertIn('Returned AI response (unverified)', page.locator('#learning-review-evidence').text_content())
        self.assertNotIn('slightly longer', page.locator('#learning-result-note').inner_text())

    def test_learning_retry_reuses_clip_and_shows_provider_backoff(self):
        self.ready_models(); self.fake_camera(); self.delayed_socket(); page = self.page
        page.route('**/api/learning/catalog', lambda route: route.fulfill(json={
            'ready': True, 'countdown_seconds': 0, 'capture_seconds': 5,
            'signs': [{'label': 'dog', 'comparison_available': True, 'video_url': None}]}))
        page.route('**/api/learning/progress/*', lambda route: route.fulfill(json={
            'status': 'retrying', 'attempt': 1,
            'message': 'Qwen is busy—retrying in 2 seconds (attempt 2 of 4)…'}))
        pending, submissions, ids = [], [], []
        def capture(route):
            submissions.append(route.request.post_data_buffer)
            ids.append(route.request.headers.get('x-review-id'))
            pending.append(route)
        page.route('**/api/learning/assess/dog', capture)
        page.route('**/api/learning/retry/saved-123', capture)
        page.goto(URL)
        page.get_by_role('tab', name='Learning').click()
        page.locator('#learning-sign').select_option('dog')
        page.locator('#learning-start').click()
        page.locator('#learning-record').click()
        page.locator('#learning-finish').click()
        page.wait_for_function("document.querySelector('#learning-review-request-status').textContent.includes('busy')")
        self.assertEqual(len(pending), 1)
        base = {'state': 'assessed', 'target': 'dog', 'focus': None,
                'similarity': dict.fromkeys(('overall', 'movement', 'location', 'handshape'), .7),
                'bands': dict.fromkeys(('overall', 'movement', 'location', 'handshape'), 'partial')}
        pending[0].fulfill(json={**base, 'outcome': 'assessment_limited', 'feedback_source': 'unavailable',
                                 'vlm_assessment': {'status': 'unavailable', 'attempts': 4, 'retryable': True},
                                 'analysis_retry_id': 'saved-123', 'analysis': {'mode': 'text', 'evidence': {'rows': []}}})
        page.get_by_text('Your attempt at Dog', exact=True).wait_for()
        button = page.locator('#learning-retry-review')
        self.assertTrue(button.is_visible())
        button.click()
        self.assertTrue(button.is_disabled())
        page.wait_for_function("document.querySelector('#learning-review-request-status').textContent.includes('busy')")
        self.assertEqual(len(submissions), 2)
        self.assertTrue(submissions[0])
        self.assertFalse(submissions[1])
        self.assertNotEqual(ids[0], ids[1])
        pending[1].fulfill(json={**base, 'outcome': 'within_range', 'feedback_source': 'qwen_text',
                                 'vlm_assessment': {'status': 'completed', 'attempts': 2},
                                 'analysis': {'mode': 'text', 'evidence': {'rows': []}}})
        page.wait_for_function("document.querySelector('#learning-review-source').textContent === 'Feedback from Qwen'")
        self.assertTrue(button.is_hidden())
        self.assertEqual(page.locator('#learning-review-request-status').inner_text(), '')

        self.assertTrue(page.locator('#learning-export-analysis').is_visible())
        with page.expect_download() as pending_download:
            page.locator('#learning-export-analysis').click()
        downloaded = pending_download.value
        self.assertEqual(downloaded.suggested_filename, 'landmark-analysis.json')

        page.locator('#learning-record').click()
        page.locator('#learning-finish').click()
        page.wait_for_function("document.querySelector('#learning-review-request-status').textContent.includes('busy')")
        self.assertEqual(len(pending),3)
        message='Qwen returned feedback, but its evidence links or instructions could not be validated.'
        diagnostic={'status':'feedback_rejected','provider_name':'Qwen','feedback_message':message,
            'output_token_limit':4096,
            'input_transmission':{'request_limit_bytes':65536,'trace_samples':12},
            'feedback_diagnostics':{'accepted':0,'rejected':2},
            'validation':[{'hand':'left','finger':'index','status':'not_established',
                'error_code':'evidence_link_invalid','reason':'Unknown evidence windows.'},
                {'hand':'right','finger':'middle','status':'not_established','error_code':'measurement_contradiction',
                 'reason':'The proposed direction opposes measured differences.',
                 'direction_check':{'status':'contradicted','margin_degrees':8}}]}
        pending[2].fulfill(json={**base,'outcome':'assessment_limited','feedback_source':'qwen_text',
            'vlm_assessment':diagnostic,'analysis':{**diagnostic,'mode':'text'},
            'review':{'available':True,'frames':[],'timestamps':[]},
            'component_assessment':{'components':[{'hand':'left','feature':'finger_extension','status':'unavailable'}]}})
        page.wait_for_function("document.querySelector('#learning-review-source').textContent.includes('feedback needs review')")
        self.assertEqual(page.locator('#learning-result-note').inner_text(),message)
        self.assertIn('Feedback accepted: 0; withheld: 2',page.locator('#learning-review-diagnostics-text').text_content())
        self.assertIn('Output limit: 4096 tokens',page.locator('#learning-review-diagnostics-text').text_content())
        self.assertIn('Request limit: 64 KiB',page.locator('#learning-review-diagnostics-text').text_content())
        self.assertNotIn('Assessed components',page.locator('#learning-review-diagnostics-text').text_content())
        self.assertIn('Evidence link needs correction',page.locator('#learning-review-evidence').text_content())
        self.assertIn('Adjustment opposes measurements',page.locator('#learning-review-evidence').text_content())
        self.assertIn('margin_degrees',page.locator('#learning-review-evidence').text_content())
        self.assertEqual(page.locator('#learning-correction-status').text_content(),'Feedback needs review')

    def test_learning_early_finish_scores_and_uncertainty(self):
        self.ready_models(); self.fake_camera(); self.delayed_socket(); page = self.page
        page.route('**/api/learning/catalog', lambda route: route.fulfill(json={
            'ready': True, 'countdown_seconds': 2, 'capture_seconds': 5,
            'signs': [{'label': 'apple', 'comparison_available': True, 'video_url': None,
                       'correction_video_url': '/static/assets/learning/apple.mp4'},
                      {'label': 'bird', 'comparison_available': True, 'video_url': None,
                       'correction_video_url': '/static/assets/learning/apple.mp4'}],
        }))
        submissions = []

        def assess(route):
            submissions.append(route.request.post_data_buffer)
            payload = {'state': 'uncertain', 'target': 'apple'} if len(submissions) > 1 else {
                'state': 'assessed', 'target': 'apple', 'examples_compared': 3,
                'similarity': {'overall': .63, 'movement': .82, 'location': .60, 'handshape': .47},
                'bands': {'overall': 'partial', 'movement': 'close', 'location': 'partial', 'handshape': 'different'},
                'feedback_version': 'landmark_corrections_v2', 'outcome': 'try_adjustment',
                'feedback_source': 'qwen_text',
                'analysis': {'mode': 'text'},
                'vlm_assessment': {'status': 'applied', 'model': 'qwen3.8-27b', 'provider_name': 'Qwen',
                                   'validation': [{'feature': 'hand_location', 'hand': 'left', 'finger': '',
                                        'observed_state': 'too_high', 'expected_state': 'lower', 'status': 'supporting',
                                        'summary': 'Aligned measurements support this correction.',
                                        'instruction': 'Lower your left hand.', 'coverage': 1., 'units': 'shoulder widths',
                                        'frames': [{'learner_frame': 14, 'actual': [-.7], 'expected_low': [-.5],
                                                    'expected_high': [-.2], 'supports': True}]}],
                                   'evidence_counts': {'learner_frames': 12, 'reference_frames': 16, 'hand_crops': 28}},
                'component_scores': {'left.location': .42},
                'range_assessment': {'version': 'landmark_ranges_v1', 'support': 8,
                                     'enabled': True, 'variant': 'default',
                                     'components': {'location': {'enabled': True, 'support': 8}}},
                'focus': {'key': 'left.location', 'code': 'HAND_TOO_HIGH', 'component': 'location',
                          'hand': 'left', 'phase': 'middle',
                          'message': 'Lower your left hand slightly during the middle of the sign.',
                          'learner_window': [.25, .65], 'reference_window': [.25, .65], 'score': .42,
                          'overlay': {'version': 'landmark_overlay_v2', 'component': 'location', 'hand': 'left',
                                      'code': 'HAND_TOO_HIGH', 'samples': [
                                          {'learner_time': .30, 'reference_time': .30,
                                           'actual': {'shoulder': [.5, .4], 'elbow': [.4, .5], 'wrist': [.45, .65]},
                                           'expected': {'shoulder': [.5, .4], 'elbow': [.4, .5], 'wrist': [.5, .55]},
                                           'tolerance': {'wrist': [.04, .04], 'elbow': [.04, .04]}, 'error': .2},
                                          {'learner_time': .50, 'reference_time': .50,
                                           'actual': {'shoulder': [.5, .4], 'elbow': [.4, .5], 'wrist': [.46, .66]},
                                           'expected': {'shoulder': [.5, .4], 'elbow': [.4, .5], 'wrist': [.5, .56]},
                                           'tolerance': {'wrist': [.04, .04], 'elbow': [.04, .04]}, 'error': .2},
                                      ], 'guide_type': 'target_region'}},
                'review': {'available': True, 'guide_available': True,
                           'video_width': 640, 'video_height': 480,
                           'timestamps': [i / 10 for i in range(41)],
                           'frames': [{'pose': [([.35, .4, 1.] if j == 11 else [.65, .4, 1.] if j == 12
                                                else [.25, .55, 1.] if j == 13 else [.75, .55, 1.] if j == 14
                                                else [.2, .7, 1.] if j == 15 else [.8, .7, 1.] if j == 16 else None)
                                               for j in range(33)], 'hands': {}} for _ in range(41)],
                           'pose_connections': [], 'hand_connections': [],
                           'errors': [{'component': 'location', 'hand': 'left',
                                       'start_time': .25, 'end_time': .65,
                                       'start_seconds': 1.4, 'end_seconds': 2.1}],
                           'guide': {'guide_type': 'target_region', 'hand': 'left',
                                     'samples': []}},
            }
            if payload.get('state') == 'assessed':
                first = {'id': 'location-first', 'source': 'vlm', 'focus': copy.deepcopy(payload['focus']),
                         'guide': copy.deepcopy(payload['review']['guide']), 'errors': copy.deepcopy(payload['review']['errors'])}
                second = copy.deepcopy(first); second['id'] = 'index-second'
                second['focus'].update(finger='index', feature='finger_extension', message='Curl your left index finger.')
                second['errors'] = [{'component': 'finger_configuration', 'hand': 'left', 'finger': 'index',
                                     'start_seconds': 2.5, 'end_seconds': 3.0}]
                second['guide'] = {'guide_type': 'evidence_only', 'hand': 'left', 'finger': 'index', 'samples': []}
                third = copy.deepcopy(second); third['id'] = 'thumb-partner'
                third['focus'].update(feature='finger_coordination', finger='thumb', related_finger='index', observed_finger='middle',
                    message='Use your left thumb and index finger instead of your middle finger.')
                third['guide'].update(feature='finger_coordination', finger='thumb', related_finger='index', observed_finger='middle')
                fourth = copy.deepcopy(second); fourth['id'] = 'little-fourth'
                fourth['focus'].update(finger='pinky', message='Curl your left little finger.')
                fourth['guide'].update(finger='pinky')
                fifth = copy.deepcopy(first); fifth['id'] = 'right-fifth'
                fifth['focus'].update(hand='right', message='Lower your right hand.')
                payload['findings'] = [first, second, third, fourth, fifth]; payload['selected_finding_id'] = first['id']
                payload['initial_finding_limit'] = 3
            route.fulfill(json=payload)

        page.route('**/api/learning/assess/apple', assess)
        page.goto(URL)
        page.get_by_role('tab', name='Learning').click()
        self.assertIn('Choose an SgSL sign', page.locator('#learning-reference-empty').inner_text())
        page.locator('#learning-sign').select_option('bird')
        page.wait_for_function("document.querySelector('#learning-reference-video').readyState >= 1")
        self.assertTrue(page.locator('#learning-reference-video').is_visible())
        self.assertTrue(page.locator('#learning-reference-empty').is_hidden())
        self.assertTrue(page.locator('#learning-start').is_enabled())
        page.locator('#learning-sign').select_option('apple')
        page.wait_for_function("document.querySelector('#learning-reference-video').readyState >= 1")
        self.assertTrue(page.locator('#learning-reference-video').is_visible())
        self.assertTrue(page.locator('#learning-reference-empty').is_hidden())
        page.locator('#learning-start').click()
        page.locator('#learning-record').click()
        page.locator('#learning-finish').click()
        page.get_by_text('Your attempt at Apple', exact=True).wait_for()
        self.assertEqual(page.locator('#learning-review-source').inner_text(), 'Feedback from Qwen')
        self.assertIn('Review: applied.', page.locator('#learning-review-diagnostics-text').text_content())
        self.assertIn('Supported', page.locator('#learning-review-evidence').text_content())
        self.assertIn('Observed: too high. Intended: lower.', page.locator('#learning-review-evidence').text_content())
        self.assertIn('expected_low', page.locator('#learning-review-evidence').text_content())
        self.assertEqual(page.locator('.learning-metric').count(), 4)
        page.locator('#learning-score-details summary').click()
        self.assertIn('Close match', page.locator('#learning-metrics').inner_text())
        self.assertTrue(page.locator('#learning-overlay-toggle').is_visible())
        self.assertTrue(page.locator('#learning-attempt-overlay').is_visible())
        self.assertTrue(page.locator('#learning-overlay-legend').is_visible())
        self.assertIn('without pausing', page.locator('#learning-playback-note').inner_text())
        # Inspect the canvas and rate before/during/after the error without a
        # hand association. Neutral shoulder/arms must remain rendered.
        rates = page.evaluate('''() => {
          const video = document.querySelector('#learning-attempt-review'); video.pause();
          let pauseCalls = 0;
          video.pause = () => { pauseCalls++; };
          Object.defineProperty(video, 'paused', {value: false, configurable: true});
          Object.defineProperty(video, 'seeking', {value: false, configurable: true});
          const canvas = document.querySelector('#learning-attempt-overlay');
          const results = [];
          for (const time of [.5, 1.75, 3.]) {
            Object.defineProperty(video, 'currentTime', {value: time, configurable: true});
            video.dispatchEvent(new Event('seeked'));
            const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
            let neutral = 0;
            for (let i = 0; i < data.length; i += 4) {
              if (Math.abs(data[i] - 214) < 3 && Math.abs(data[i+1] - 230) < 3 && data[i+3] > 200) neutral++;
            }
            const scale = Math.min(canvas.width / video.videoWidth, canvas.height / video.videoHeight);
            const left = (canvas.width - video.videoWidth * scale) / 2;
            const top = (canvas.height - video.videoHeight * scale) / 2;
            const segments = [[.5,.4], [.3,.475], [.225,.625], [.7,.475], [.775,.625]].map(([x,y]) => {
              const pixels = canvas.getContext('2d').getImageData(
                Math.round(left + x * video.videoWidth * scale) - 6,
                Math.round(top + y * video.videoHeight * scale) - 6, 12, 12).data;
              for (let j = 0; j < pixels.length; j += 4) {
                if (Math.abs(pixels[j] - 214) < 3 && Math.abs(pixels[j+1] - 230) < 3 && pixels[j+3] > 200) return true;
              }
              return false;
            });
            results.push({rate: video.playbackRate, neutral, segments});
          }
          delete video.currentTime; delete video.pause; delete video.paused; delete video.seeking;
          return {results, pauseCalls};
        }''')
        self.assertEqual(rates['pauseCalls'], 0)
        self.assertEqual([item['rate'] for item in rates['results']], [1, .25, 1])
        self.assertTrue(all(item['neutral'] > 20 for item in rates['results']))
        self.assertTrue(all(all(item['segments']) for item in rates['results']), str(rates))
        choices = page.locator('#learning-finding-selector button:not([data-action])')
        self.assertEqual(choices.count(), 5)
        self.assertEqual(page.locator('#learning-finding-selector button:not([data-action]):visible').count(),3)
        more = page.locator('#learning-finding-selector button[data-action="more-corrections"]')
        self.assertIn('(2)',more.inner_text())
        more.click()
        self.assertEqual(page.locator('#learning-finding-selector button:not([data-action]):visible').count(),5)
        choices.nth(3).click()
        self.assertEqual(page.locator('#learning-correction-message').inner_text(),'Curl your left little finger.')
        self.assertEqual(len(submissions),1)
        choices.nth(1).click()
        self.assertEqual(page.locator('#learning-correction-message').inner_text(), 'Curl your left index finger.')
        self.assertEqual(page.locator('#learning-finding-selector button').nth(1).get_attribute('aria-pressed'), 'true')
        choices.nth(2).click()
        self.assertIn('thumb + index (instead of middle)', choices.nth(2).inner_text())
        self.assertEqual(page.locator('#learning-correction-message').inner_text(), 'Use your left thumb and index finger instead of your middle finger.')
        more.click()
        self.assertEqual(page.locator('#learning-finding-selector button:not([data-action]):visible').count(),3)
        self.assertEqual(len(submissions), 1)
        page.locator('#learning-correction-slow').click()
        self.assertEqual(page.locator('#learning-attempt-review').evaluate('(video) => video.playbackRate'), 1)
        page.locator('#learning-correction-guide').uncheck()
        self.assertFalse(page.locator('#learning-correction-guide').is_checked())
        self.assertTrue(submissions[0])
        self.assertEqual(page.evaluate('testSockets.length'), 0)

        page.locator('#learning-record').click()
        page.locator('#learning-finish').click()
        page.get_by_text('No confident match', exact=True).wait_for()
        self.assertTrue(page.locator('#learning-metrics').is_hidden())

        page.locator('#learning-record').click()
        page.get_by_role('tab', name='Recognition').click()
        self.assertTrue(page.evaluate("testStream.getTracks().every(track => track.readyState === 'ended')"))
        self.assertEqual(len(submissions), 2)
        self.assertTrue(page.locator('#learning-panel').is_hidden())


if __name__=='__main__':unittest.main()
