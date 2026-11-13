"""Capture acceptance checks with a video-backed fake camera; never a real webcam."""
import os
from pathlib import Path
import sys
import unittest
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
URL=os.environ.get('SGSL_DEMO_URL','http://127.0.0.1:8012')


class BrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playwright=sync_playwright().start()
        cls.browser=cls.playwright.chromium.launch(args=['--use-angle=metal'] if sys.platform=='darwin' else [])

    @classmethod
    def tearDownClass(cls):
        cls.browser.close();cls.playwright.stop()

    def setUp(self):
        self.page=self.browser.new_page(viewport={'width':1440,'height':1100})
        self.errors=[]
        self.page.on('pageerror',lambda e:self.errors.append(str(e)))

    def tearDown(self):
        self.page.close();self.assertEqual(self.errors,[])

    def fake_camera(self, overlays=True):
        clip=ROOT/'dataset/processed/signer_01/Apple/front.mp4'
        if not clip.is_file(): self.skipTest('Requires private processed reference video')
        self.page.route('**/fixture.mp4', lambda route: route.fulfill(path=str(clip), content_type='video/mp4'))
        self.page.add_init_script('''navigator.mediaDevices.getUserMedia = async () => {
          const source=document.createElement('video');
          source.src='/fixture.mp4';source.muted=true;source.loop=true;source.playsInline=true;
          source.style.display='none';document.body.append(source);await source.play();
          const stream=source.captureStream();window.testCameraStream=stream;return stream;
        };''')
        if not overlays:
            self.page.route('**/holistic.js', lambda route: route.abort())

    def test_layout_and_metadata(self):
        page=self.page;page.goto(URL)
        page.get_by_text('SgSL recognition ready',exact=True).wait_for()
        self.assertEqual(page.locator('.sign-chip').count(),35)
        self.assertIn('held-out clips',page.locator('#evaluation-note').text_content())
        self.assertIn('memory',page.locator('.camera-note').inner_text())
        self.assertEqual(page.locator('#live').count(),0)
        for width in (390,768,1440):
            page.set_viewport_size({'width':width,'height':900})
            self.assertFalse(page.evaluate('document.documentElement.scrollWidth > innerWidth'))

    def test_real_capture_prediction_stop_restart(self):
        self.fake_camera();page=self.page
        requests=[]
        page.on('request',lambda r:requests.append(r) if r.url.endswith('/api/capture') else None)
        page.goto(URL);page.locator('#mode-manual').check();page.locator('#start').click()
        with page.expect_response('**/api/capture',timeout=60000) as response:
            page.locator('#capture').click()
        result=response.value.json()
        self.assertEqual(result['status'],'ok')
        accepted=result['decision']['state']=='accepted'
        label=result['decision']['label'].capitalize() if accepted else 'Unknown'
        page.wait_for_function("label=>document.getElementById('top-label').textContent===label",arg=label)
        self.assertEqual(page.locator('.score-row').count(),3 if accepted else 0)
        self.assertEqual(len(requests),1)
        self.assertTrue(requests[0].headers['content-type'].startswith('video/'))
        self.assertIn('active',page.locator('#inference-info').inner_text())
        self.assertTrue(page.locator('#capture').is_enabled())
        page.locator('#stop').click()
        self.assertEqual(page.locator('.score-row').count(),0)
        self.assertTrue(page.evaluate("testCameraStream.getTracks().every(t=>t.readyState==='ended')"))
        page.locator('#start').click()
        page.wait_for_function("!document.getElementById('capture').disabled")
        page.evaluate("""() => {Object.defineProperty(document,'hidden',{get:()=>true,configurable:true});document.dispatchEvent(new Event('visibilitychange'));}""")
        self.assertEqual(page.locator('#camera-status').inner_text(),'Camera off')
        self.assertIn('tab was hidden',page.locator('#notice').inner_text())

    def test_cancel_during_countdown_and_recording_without_overlay(self):
        self.fake_camera(overlays=False);page=self.page
        requests=[]
        page.on('request',lambda r:requests.append(r) if r.url.endswith('/api/capture') else None)
        page.goto(URL);page.locator('#mode-manual').check();page.locator('#start').click();page.locator('#capture').click()
        page.locator('#cancel').click();page.wait_for_timeout(2300)
        self.assertEqual(requests,[])
        page.locator('#capture').click()
        page.wait_for_function("document.getElementById('capture-banner').textContent.startsWith('Sign now')")
        page.locator('#cancel').click();page.wait_for_timeout(3300)
        self.assertEqual(requests,[])
        self.assertTrue(page.locator('#capture').is_enabled())
        self.assertEqual(page.locator('#top-label').inner_text(),'Capture cancelled')

    def test_cancel_ignores_late_response(self):
        self.fake_camera(overlays=False);page=self.page
        page.add_init_script('''const originalFetch=window.fetch.bind(window);
          window.fetch=(url,options)=>url==='/api/capture' ? new Promise(resolve=>{
            window.finishLateCapture=()=>resolve(new Response(JSON.stringify({language:'sgsl',status:'ok',
              top3:[{label:'apple',score:.9}],quality:{frames:70},active_interval:{frames:40},extraction_ms:10,inference_ms:10}),
              {status:200,headers:{'Content-Type':'application/json'}}));
          }) : originalFetch(url,options);''')
        page.goto(URL);page.locator('#mode-manual').check();page.locator('#start').click();page.locator('#capture').click()
        page.wait_for_function('typeof window.finishLateCapture === "function"',timeout=15000)
        page.locator('#cancel').click();page.evaluate('window.finishLateCapture()')
        page.wait_for_timeout(100)
        self.assertEqual(page.locator('.score-row').count(),0)
        self.assertEqual(page.locator('#top-label').inner_text(),'Capture cancelled')

    def test_denied_camera_and_missing_model(self):
        page=self.page
        page.add_init_script("navigator.mediaDevices.getUserMedia=async()=>{throw new DOMException('Denied','NotAllowedError')}")
        page.goto(URL);page.locator('#mode-manual').check();page.locator('#start').click()
        page.get_by_text('Camera permission was denied.',exact=False).wait_for()
        self.assertTrue(page.locator('#start').is_enabled())
        page.route('**/api/models',lambda route:route.fulfill(status=503,body='unavailable'))
        page.reload();page.get_by_text('Models unavailable',exact=True).wait_for()
        self.assertTrue(page.locator('#start').is_enabled())

    def synthetic_tracker(self):
        # Deterministic tracking for gesture-boundary/lifecycle tests only.
        self.page.add_init_script('''window.motionMode='still'; window.Holistic=class {
          setOptions(){} async initialize(){} async reset(){} async close(){}
          onResults(callback){this.callback=callback;}
          async send(){
            const x=window.motionMode==='move' ? .4+(performance.now()%600)/3000 : .45;
            const pose=Array.from({length:33},()=>({x:.5,y:.5,z:0,visibility:1}));
            pose[11].x=.35;pose[12].x=.65;
            const hand=Array.from({length:21},(_,i)=>({x:x+(i%4)*.012,y:.55+Math.floor(i/4)*.012,z:0}));
            this.callback({poseLandmarks:pose,leftHandLandmarks:window.motionMode==='absent'?undefined:hand});
          }
        };''')

    def test_model_switch_ignores_late_prediction(self):
        self.fake_camera();self.synthetic_tracker();page=self.page
        page.add_init_script('''const original=fetch.bind(window);window.fetch=(url,options)=>url==='/api/capture'?new Promise(resolve=>{
          window.resolveOld=()=>resolve(new Response(JSON.stringify({language:'sgsl',status:'ok',quality:{frames:60},top3:[{label:'apple',score:.99}]}),{status:200}));
        }):original(url,options);''')
        page.goto(URL);page.locator('#mode-manual').check();page.locator('#start').click();page.locator('#capture').click()
        page.wait_for_function("typeof resolveOld==='function'")
        page.locator('#explore-other').click();page.evaluate('resolveOld()');page.wait_for_timeout(200)
        self.assertEqual(page.locator('.score-row').count(),0)
        self.assertEqual(page.locator('#result-language').inner_text(),'ASL MODEL')
        self.assertTrue(page.locator('#capture').is_enabled())

    def test_search_practice_target_and_model_details(self):
        page=self.page;page.goto(URL)
        page.get_by_text('SgSL recognition ready',exact=True).wait_for()
        self.assertTrue(page.locator('#capture').is_hidden())
        self.assertEqual(page.locator('#session-state').inner_text(),'Camera off')
        page.locator('#sign-search').fill('app')
        self.assertEqual(page.locator('.sign-chip:visible').count(),2)
        apple=page.locator('.sign-chip[data-label="apple"]')
        apple.focus();page.keyboard.press('Space')
        self.assertEqual(apple.get_attribute('aria-pressed'),'true')
        self.assertEqual(page.locator('#practice-target').inner_text(),'Apple')
        page.locator('#sign-search').fill('not-a-sign')
        self.assertTrue(page.locator('#no-signs').is_visible())
        self.assertEqual(page.locator('#vocabulary-count').inner_text(),'0 of 35')
        page.locator('#sign-search').fill('')
        page.locator('#explore-other').click();page.locator('#explore-sgsl').click()
        self.assertEqual(apple.get_attribute('aria-pressed'),'true')
        page.locator('#clear-target').click()
        self.assertEqual(page.locator('#practice-target').inner_text(),'Free exploration')
        page.locator('#model-info summary').click()
        self.assertTrue(page.locator('#model-info').evaluate('(el)=>el.open'))
        self.assertIn('held-out clips',page.locator('#evaluation-note').text_content())
        self.assertIn('held-out clips',page.locator('#evaluation-note').text_content())
        self.assertIn(page.request.get(URL+'/api/models').json()['sgsl']['pipeline'].upper(),page.locator('#model-detail').text_content())

    def test_target_does_not_bias_request_and_history_is_ephemeral(self):
        self.fake_camera();self.synthetic_tracker();page=self.page;payloads=[]
        def predict(route):
            payloads.append(route.request.post_data_json)
            accepted=len(payloads)>1
            route.fulfill(json={'language':'asl','status':'ok','quality':{'frames':35},
                'decision':{'state':'accepted' if accepted else 'unknown','label':'dog' if accepted else None,'reason':'accepted' if accepted else 'low_score'},
                'top3':[{'label':'dog','score':.85 if accepted else .35},{'label':'bird','score':.1},{'label':'apple','score':.05}]})
        page.route('**/api/predict/asl',predict)
        page.goto(URL);page.locator('#mode-manual').check();page.locator('#explore-other').click()
        page.locator('.sign-chip[data-label="apple"]').click()
        page.locator('#start').click();page.locator('#capture').click()
        page.wait_for_function("document.getElementById('top-label').textContent==='Unknown'",timeout=15000)
        self.assertEqual(set(payloads[0]),{'feature_version','landmark_stage','frames'})
        self.assertEqual(page.locator('#history-list li').count(),0)
        self.assertEqual(page.locator('.score-row').count(),0)
        page.locator('#capture').click()
        page.wait_for_function("document.querySelectorAll('#history-list li').length===1",timeout=15000)
        self.assertEqual(page.locator('#top-label').inner_text(),'Dog')
        self.assertEqual(page.locator('#result-tag').inner_text(),'Top match')
        self.assertIn('Target: Apple',page.locator('#history-list').inner_text())
        self.assertIn('ASL',page.locator('#history-list').inner_text())
        self.assertIn('Dog',page.locator('#history-list').inner_text())
        page.locator('#explore-sgsl').click()
        self.assertEqual(page.locator('#history-list li').count(),1)
        page.locator('#clear-history').click()
        self.assertTrue(page.locator('#history-empty').is_visible())
        self.assertTrue(page.locator('#clear-history').is_disabled())
        page.locator('#explore-other').click();page.locator('#capture').click()
        page.wait_for_function("document.querySelectorAll('#history-list li').length===1",timeout=15000)
        page.reload();page.get_by_text('SgSL recognition ready',exact=True).wait_for()
        self.assertEqual(page.locator('#history-list li').count(),0)
        self.assertEqual(page.locator('#practice-target').inner_text(),'Free exploration')


if __name__=='__main__':unittest.main()
