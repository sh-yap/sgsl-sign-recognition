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
        page.get_by_text('SgSL model ready',exact=True).wait_for()
        self.assertEqual(page.locator('.sign-chip').count(),35)
        self.assertIn('47.22%',page.locator('#evaluation-note').text_content())
        self.assertIn('memory',page.locator('.camera-note').inner_text())
        self.assertEqual(page.locator('#live').count(),0)
        for width in (390,768,1440):
            page.set_viewport_size({'width':width,'height':900})
            self.assertFalse(page.evaluate('document.documentElement.scrollWidth > innerWidth'))

    def test_real_capture_prediction_stop_restart(self):
        self.fake_camera();page=self.page
        requests=[]
        page.on('request',lambda r:requests.append(r) if r.url.endswith('/api/capture') else None)
        page.goto(URL);page.locator('#capture-mode').select_option('manual');page.locator('#start').click();page.locator('#capture').click()
        page.wait_for_function("document.querySelectorAll('.score-row').length===3",timeout=60000)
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
        page.goto(URL);page.locator('#capture-mode').select_option('manual');page.locator('#start').click();page.locator('#capture').click()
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
        page.goto(URL);page.locator('#capture-mode').select_option('manual');page.locator('#start').click();page.locator('#capture').click()
        page.wait_for_function('typeof window.finishLateCapture === "function"',timeout=15000)
        page.locator('#cancel').click();page.evaluate('window.finishLateCapture()')
        page.wait_for_timeout(100)
        self.assertEqual(page.locator('.score-row').count(),0)
        self.assertEqual(page.locator('#top-label').inner_text(),'Capture cancelled')

    def test_denied_camera_and_missing_model(self):
        page=self.page
        page.add_init_script("navigator.mediaDevices.getUserMedia=async()=>{throw new DOMException('Denied','NotAllowedError')}")
        page.goto(URL);page.locator('#capture-mode').select_option('manual');page.locator('#start').click()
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

    def test_motion_boundaries_idle_occlusion_and_rearm(self):
        page=self.page;page.goto(URL)
        result=page.evaluate('''async()=>{
          const {MotionGate,packHolistic}=await import('/static/motion.js');
          const gate=new MotionGate(),events=[];let now=0;
          const pose=Array.from({length:33},()=>({x:.5,y:.5,z:0,visibility:1}));pose[11].x=.35;pose[12].x=.65;
          function tick(x,visible=true){now+=80;const r={poseLandmarks:pose,leftHandLandmarks:visible?Array.from({length:21},()=>({x,y:.5,z:0})):undefined};const e=gate.sample(r,now);if(e)events.push(e);return r;}
          for(let i=0;i<40;i++)tick(.5+(i%2)*.0001);
          const idle=[...events];
          for(let i=0;i<8;i++)tick(.8,false);for(let i=0;i<8;i++)tick(.8);
          const occlusion=[...events];
          for(let i=0;i<10;i++)tick(.8+i*.015);
          for(let i=0;i<40;i++)tick(.935);
          const once=[...events];
          for(let i=0;i<40;i++)tick(.935);
          const held=[...events];
          gate.reset();for(let i=0;i<12;i++)tick(.5);for(let i=0;i<10;i++)tick(.5+i*.015);for(let i=0;i<30;i++)tick(.635);
          const packed=packHolistic(tick(.5));
          return {idle,occlusion,once,held,events,packing:[packed.length,packed[11][3],packed[33][3],packed[54][3]]};
        }''')
        self.assertEqual(result['idle'],['ready'])
        self.assertEqual(result['occlusion'],['ready'])
        self.assertEqual(result['once'],['ready','start','finish'])
        self.assertEqual(result['held'],result['once'])
        self.assertEqual(result['events'],['ready','start','finish']*2)
        self.assertEqual(result['packing'],[75,1,1,0])

    def test_live_idle_sign_pause_and_second_sign(self):
        self.fake_camera();self.synthetic_tracker();page=self.page
        requests=[]
        page.route('**/api/capture',lambda route:(requests.append(route.request),route.fulfill(json={
            'language':'sgsl','status':'ok','top3':[{'label':'apple','score':.9},{'label':'bird','score':.05},{'label':'dog','score':.02}],
            'quality':{'frames':60},'active_interval':{'frames':40}})))
        page.goto(URL);page.locator('#start').click()
        page.get_by_text('Ready · perform one sign',exact=True).wait_for()
        page.wait_for_timeout(1500);self.assertEqual(requests,[])
        for count in (1,2):
            page.evaluate("window.motionMode='move'")
            page.get_by_text('Signing · pause when finished',exact=True).wait_for()
            page.wait_for_timeout(700);page.evaluate("window.motionMode='still'")
            page.wait_for_function("document.getElementById('top-label').textContent==='Apple'",timeout=10000)
            self.assertEqual(len(requests),count)
            page.get_by_text('Ready · perform one sign',exact=True).wait_for()
            page.wait_for_timeout(1200);self.assertEqual(len(requests),count)
        page.locator('#cancel').click()
        self.assertEqual(page.locator('#capture-mode').input_value(),'manual')
        page.evaluate("window.motionMode='move'");page.wait_for_timeout(1500)
        self.assertEqual(len(requests),2)

    def test_asl_only_and_compare_real_endpoints(self):
        self.fake_camera();page=self.page;requests=[]
        page.on('request',lambda r:requests.append(r.url) if '/api/capture' in r.url or '/api/predict/asl' in r.url else None)
        page.goto(URL);page.locator('#capture-mode').select_option('manual')
        page.locator('#language').select_option('asl');page.locator('#start').click()
        page.locator('#capture').click();page.wait_for_function("document.querySelectorAll('#scores .score-row').length===3",timeout=60000)
        self.assertTrue(any('/api/predict/asl' in r for r in requests))
        self.assertFalse(any('/api/capture' in r for r in requests))
        page.locator('#language').select_option('compare')
        self.assertEqual(page.locator('.score-row').count(),0)
        page.locator('#capture').click();page.wait_for_function("document.querySelectorAll('.score-row').length===6",timeout=60000)
        self.assertTrue(any('/api/capture' in r for r in requests))
        self.assertEqual(page.locator('#result-language').inner_text(),'SgSL MODEL')
        self.assertIn('Different test sets',page.locator('#evaluation-note').text_content())
        for width in (390,768,1440):
            page.set_viewport_size({'width':width,'height':900})
            self.assertFalse(page.evaluate('document.documentElement.scrollWidth > innerWidth'))

    def test_model_switch_ignores_late_prediction(self):
        self.fake_camera();self.synthetic_tracker();page=self.page
        page.add_init_script('''const original=fetch.bind(window);window.fetch=(url,options)=>url==='/api/capture'?new Promise(resolve=>{
          window.resolveOld=()=>resolve(new Response(JSON.stringify({language:'sgsl',status:'ok',quality:{frames:60},top3:[{label:'apple',score:.99}]}),{status:200}));
        }):original(url,options);''')
        page.goto(URL);page.locator('#capture-mode').select_option('manual');page.locator('#start').click();page.locator('#capture').click()
        page.wait_for_function("typeof resolveOld==='function'")
        page.locator('#language').select_option('asl');page.evaluate('resolveOld()');page.wait_for_timeout(200)
        self.assertEqual(page.locator('.score-row').count(),0)
        self.assertEqual(page.locator('#result-language').inner_text(),'ASL MODEL')
        self.assertTrue(page.locator('#capture').is_enabled())

    def test_live_compare_with_real_video_and_model_requests(self):
        self.fake_camera();self.synthetic_tracker();page=self.page;requests=[]
        page.on('request',lambda r:requests.append(r.url) if '/api/capture' in r.url or '/api/predict/asl' in r.url else None)
        page.goto(URL);page.locator('#language').select_option('compare');page.locator('#start').click()
        page.get_by_text('Ready · perform one sign',exact=True).wait_for()
        page.wait_for_timeout(1300)  # Exercise idle recorder rotation before onset.
        self.assertEqual(requests,[])
        page.evaluate("window.motionMode='move'")
        page.get_by_text('Signing · pause when finished',exact=True).wait_for()
        page.wait_for_timeout(800);page.evaluate("window.motionMode='still'")
        page.wait_for_function("document.querySelectorAll('.score-row').length===6",timeout=60000)
        self.assertEqual(len(requests),2)
        self.assertIn('active',page.locator('#inference-info').inner_text())
        page.get_by_text('Ready · perform one sign',exact=True).wait_for()
        page.wait_for_timeout(1000);self.assertEqual(len(requests),2)

    def test_live_long_gesture_and_tracker_failure(self):
        self.fake_camera();self.synthetic_tracker();page=self.page;requests=[]
        page.on('request',lambda r:requests.append(r) if r.url.endswith('/api/capture') else None)
        page.goto(URL);page.locator('#start').click()
        page.get_by_text('Ready · perform one sign',exact=True).wait_for();page.evaluate("window.motionMode='move'")
        page.locator('#top-label').filter(has_text='Gesture too long').wait_for(timeout=10000)
        self.assertEqual(requests,[])
        page.wait_for_timeout(1000);self.assertEqual(requests,[])
        page.locator('#stop').click();page.locator('#start').click()
        page.wait_for_timeout(1000)
        # Replace the graph with a rejected send, exercising its real failure path.
        page.evaluate("() => {Holistic.prototype.send=async()=>{throw new Error('test failure')}}")
        page.get_by_text('Tracking unavailable',exact=True).first.wait_for()
        self.assertEqual(requests,[])
        page.locator('#capture-mode').select_option('manual')
        self.assertTrue(page.locator('#capture').is_enabled())
        page.locator('#language').select_option('asl')
        self.assertTrue(page.locator('#capture').is_disabled())

    def test_search_practice_target_and_model_details(self):
        page=self.page;page.goto(URL)
        page.get_by_text('SgSL model ready',exact=True).wait_for()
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
        page.locator('#language').select_option('compare')
        self.assertEqual(apple.get_attribute('aria-pressed'),'true')
        page.locator('#clear-target').click()
        self.assertEqual(page.locator('#practice-target').inner_text(),'Free practice')
        page.get_by_role('link',name='About the models',exact=True).click()
        self.assertTrue(page.locator('#model-info').evaluate('(el)=>el.open'))
        self.assertIn('47.22%',page.locator('#evaluation-note').text_content())
        self.assertIn('80.00%',page.locator('#evaluation-note').text_content())
        self.assertIn('Explicit legacy V2 mode',page.locator('#pipeline-note').inner_text())

    def test_target_does_not_bias_request_and_history_is_ephemeral(self):
        self.fake_camera();self.synthetic_tracker();page=self.page;payloads=[]
        def predict(route):
            payloads.append(route.request.post_data_json)
            route.fulfill(json={'language':'asl','status':'ok','quality':{'frames':35},
                'top3':[{'label':'dog','score':.35},{'label':'bird','score':.25},{'label':'apple','score':.2}]})
        page.route('**/api/predict/asl',predict)
        page.goto(URL);page.locator('#capture-mode').select_option('manual');page.locator('#language').select_option('asl')
        page.locator('.sign-chip[data-label="apple"]').click()
        page.locator('#start').click();page.locator('#capture').click()
        page.wait_for_function("document.querySelectorAll('#history-list li').length===1",timeout=15000)
        self.assertEqual(set(payloads[0]),{'feature_version','landmark_stage','frames'})
        self.assertEqual(page.locator('#top-label').inner_text(),'Dog')
        self.assertEqual(page.locator('#result-tag').inner_text(),'Uncertain')
        self.assertIn('Target: Apple',page.locator('#history-list').inner_text())
        self.assertIn('ASL',page.locator('#history-list').inner_text())
        self.assertIn('Dog',page.locator('#history-list').inner_text())
        page.locator('#language').select_option('sgsl')
        self.assertEqual(page.locator('#history-list li').count(),1)
        page.locator('#clear-history').click()
        self.assertTrue(page.locator('#history-empty').is_visible())
        self.assertTrue(page.locator('#clear-history').is_disabled())
        page.locator('#language').select_option('asl');page.locator('#capture').click()
        page.wait_for_function("document.querySelectorAll('#history-list li').length===1",timeout=15000)
        page.reload();page.get_by_text('SgSL model ready',exact=True).wait_for()
        self.assertEqual(page.locator('#history-list li').count(),0)
        self.assertEqual(page.locator('#practice-target').inner_text(),'Free practice')


if __name__=='__main__':unittest.main()
