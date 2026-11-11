"""V3 readiness UI checks. Mocked model metadata does not imply trained weights exist."""
import copy
import os
import unittest
from playwright.sync_api import sync_playwright

URL=os.environ.get('SGSL_DEMO_URL','http://127.0.0.1:8012')


class V3BrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime=sync_playwright().start();cls.browser=cls.runtime.chromium.launch()

    @classmethod
    def tearDownClass(cls): cls.browser.close();cls.runtime.stop()

    def setUp(self):
        self.page=self.browser.new_page(viewport={'width':1440,'height':1000})
        self.errors=[];self.page.on('pageerror',lambda e:self.errors.append(str(e)))
        self.models=self.page.request.get(URL+'/api/models').json()

    def tearDown(self): self.page.close();self.assertEqual(self.errors,[])

    def test_missing_v3_is_explicit_and_asl_stays_selectable(self):
        models=copy.deepcopy(self.models)
        models['sgsl']={'ready':False,'language':'sgsl','pipeline':'v3','error':'V3 trained files are missing. Supply best.pt and complete.json.'}
        self.page.route('**/api/models',lambda route:route.fulfill(json=models))
        page=self.page;page.goto(URL)
        page.get_by_text('SgSL V3 unavailable',exact=True).wait_for()
        self.assertTrue(page.locator('#start').is_enabled())
        self.assertIn('best.pt',page.locator('#notice').inner_text())
        self.assertNotIn('47.22',page.locator('#evaluation-note').text_content())
        page.locator('#language').select_option('compare');self.assertTrue(page.locator('#start').is_enabled())
        page.locator('#language').select_option('asl')
        self.assertTrue(page.locator('#start').is_enabled())
        self.assertEqual(page.locator('#model-status').inner_text(),'ASL model ready')
        for width in (390,768,1440):
            page.set_viewport_size({'width':width,'height':900})
            self.assertFalse(page.evaluate('document.documentElement.scrollWidth>innerWidth'))

    def test_ready_v3_ensemble_shows_contract_without_invented_accuracy(self):
        models=copy.deepcopy(self.models)
        models['sgsl']={'ready':True,'language':'sgsl','pipeline':'v3','classes':models['asl']['classes'],
                       'model_name':'ft2_hand_dropout','view_regime':'all_views','fold':1,'seeds':[7,42,1337],
                       'model_count':3,'seed':None,'test_top1':None,'test_clips':108}
        self.page.route('**/api/models',lambda route:route.fulfill(json=models))
        page=self.page;page.goto(URL);page.get_by_text('SgSL model ready',exact=True).wait_for()
        self.assertTrue(page.locator('#start').is_enabled())
        self.assertIn('3-model ensemble',page.locator('#model-detail').text_content())
        self.assertIn('configuration D',page.locator('#model-detail').text_content())
        self.assertIn('has not been verified',page.locator('#evaluation-note').text_content())
        self.assertNotIn('0.00%',page.locator('#evaluation-note').text_content())
        self.assertNotIn('NaN',page.locator('#evaluation-note').text_content())
        self.assertIn('640-pixel VIDEO',page.locator('#pipeline-note').text_content())
        page.locator('#language').select_option('compare')
        self.assertEqual(page.locator('#model-status').inner_text(),'Both models ready')
        self.assertEqual(page.locator('.sign-chip').count(),35)

    def fake_camera_and_tracker(self):
        self.page.add_init_script("""window.recordings=0;
          const Recorder=MediaRecorder;window.MediaRecorder=class extends Recorder {
            constructor(...args){super(...args);window.recordings++;}
          };
          navigator.mediaDevices.getUserMedia=async()=>{
            const canvas=document.createElement('canvas');canvas.width=640;canvas.height=480;
            const ctx=canvas.getContext('2d');ctx.fillRect(0,0,640,480);
            const stream=canvas.captureStream(24);window.testStream=stream;
            const timer=setInterval(()=>ctx.fillRect(0,0,640,480),40);
            stream.getVideoTracks()[0].addEventListener('ended',()=>clearInterval(timer));return stream;
          };
          window.Holistic=class {
            setOptions(){} async initialize(){} async reset(){} async close(){}
            onResults(callback){this.callback=callback;}
            async send(){const pose=Array.from({length:33},()=>({x:.5,y:.5,z:0,visibility:1}));
              pose[11].x=.35;pose[12].x=.65;
              const hand=Array.from({length:21},(_,i)=>({x:.4+i*.005,y:.5,z:0}));
              this.callback({poseLandmarks:pose,leftHandLandmarks:hand});}
          };""")

    def test_missing_model_camera_preview_never_records_or_predicts(self):
        self.fake_camera_and_tracker();page=self.page
        models=copy.deepcopy(self.models)
        models['sgsl']={'ready':False,'pipeline':'v3','error':'Missing V3 checkpoint.'}
        page.route('**/api/models',lambda route:route.fulfill(json=models))
        requests=[];page.on('request',lambda r:requests.append(r.url) if r.method=='POST' else None)
        page.goto(URL);page.locator('#start').click()
        page.wait_for_function("document.querySelector('#track-left b').textContent==='Tracked'")
        self.assertEqual(page.locator('#session-state').inner_text(),'Preview only')
        self.assertTrue(page.locator('#video').is_visible())
        page.wait_for_timeout(2200)
        self.assertEqual(page.evaluate('window.recordings'),0)
        self.assertEqual(requests,[])
        page.locator('#capture-mode').select_option('manual')
        self.assertTrue(page.locator('#capture').is_disabled())
        page.locator('#capture').dispatch_event('click')
        self.assertEqual(page.evaluate('window.recordings'),0)
        page.locator('#stop').click()
        self.assertTrue(page.evaluate("testStream.getTracks().every(t=>t.readyState==='ended')"))
        page.locator('#start').click();page.wait_for_function("document.getElementById('camera-status').textContent==='Camera on'")
        page.locator('#language').select_option('asl')
        page.wait_for_function("!document.getElementById('capture').disabled")
        page.locator('#capture').click()
        page.wait_for_function("document.getElementById('capture-banner').textContent.startsWith('Sign now')")
        page.locator('#language').select_option('sgsl')
        self.assertTrue(page.locator('#video').is_visible())
        self.assertTrue(page.evaluate("testStream.getTracks().every(t=>t.readyState==='live')"))
        page.wait_for_timeout(3300)
        self.assertEqual(requests,[])
        self.assertEqual(page.locator('#session-state').inner_text(),'Preview only')
        self.assertEqual(page.locator('.score-row').count(),0)

    def test_camera_preview_when_model_metadata_request_fails(self):
        self.fake_camera_and_tracker();page=self.page
        page.route('**/api/models',lambda route:route.fulfill(status=503,body='unavailable'))
        page.goto(URL);page.get_by_text('Models unavailable',exact=True).wait_for()
        page.locator('#start').click()
        page.wait_for_function("document.querySelector('#track-left b').textContent==='Tracked'")
        self.assertEqual(page.locator('#session-state').inner_text(),'Preview only')
        self.assertEqual(page.evaluate('window.recordings'),0)


if __name__=='__main__': unittest.main()
