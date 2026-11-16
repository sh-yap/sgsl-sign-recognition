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


    def test_learning_early_finish_scores_and_uncertainty(self):
        self.ready_models(); self.fake_camera(); self.delayed_socket(); page = self.page
        page.route('**/api/learning/catalog', lambda route: route.fulfill(json={
            'ready': True, 'countdown_seconds': 2, 'capture_seconds': 5,
            'signs': [{'label': 'apple', 'comparison_available': True, 'video_url': None},
                      {'label': 'bird', 'comparison_available': True, 'video_url': None}],
        }))
        submissions = []

        def assess(route):
            submissions.append(route.request.post_data_buffer)
            payload = {'state': 'uncertain', 'target': 'apple'} if len(submissions) > 1 else {
                'state': 'assessed', 'target': 'apple', 'examples_compared': 3,
                'similarity': {'overall': .63, 'movement': .82, 'location': .60, 'handshape': .47},
                'bands': {'overall': 'partial', 'movement': 'close', 'location': 'partial', 'handshape': 'different'},
            }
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
        self.assertEqual(page.locator('.learning-metric').count(), 4)
        self.assertIn('Close match', page.locator('#learning-metrics').inner_text())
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
