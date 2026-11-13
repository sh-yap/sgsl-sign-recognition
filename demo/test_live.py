"""Continuous streaming, bounded memory and websocket lifecycle checks."""
from pathlib import Path
import json
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock,patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from demo.live import LiveSession
from demo.server import app


def frame(x=.3):
    raw=np.zeros((75,4),dtype=np.float32);raw[:33,3]=1
    raw[11,:2]=[.3,.4];raw[12,:2]=[.7,.4]
    raw[33:54,:2]=[x,.5];raw[33:54,3]=1
    return raw


class Predictor:
    def __init__(self):self.lengths=[]
    def predict(self,raw,reference=None):
        self.lengths.append(len(raw))
        if reference is not None:np.testing.assert_array_equal(raw[:,:33],reference[:,:33])
        return {'status':'ok','language':'asl','top3':[{'label':'apple' if raw[-1,33,0]<.5 else 'dog','score':.8}, {'label':'bird','score':.1}],
                'quality':{'frames':len(raw)}}


class LiveTests(unittest.TestCase):
    def test_long_stream_keeps_predicting_with_bounded_recent_history(self):
        predictor=Predictor();live=LiveSession('asl',predictor);predictions=[]
        for index in range(400):
            result=live.push(index*100,frame(.3 if index<200 else .7))
            if result['type']=='prediction':predictions.append(result['top3'][0]['label'])
        self.assertGreater(len(predictions),60)
        self.assertIn('apple',predictions);self.assertIn('dog',predictions)
        self.assertLessEqual(max(predictor.lengths),31)
        self.assertLessEqual(len(live.frames),31)
        self.assertEqual(len(live.timestamps),len(live.frames))
        live.close();self.assertEqual(len(live.frames),0)

    def test_missing_hands_clear_stale_context_then_rearm(self):
        live=LiveSession('asl',Predictor())
        for index in range(20):live.push(index*100,frame())
        for index in range(3):result=live.push(2000+index*100,np.zeros((75,4),dtype=np.float32))
        self.assertEqual(result['type'],'idle');self.assertEqual(len(live.frames),0)
        self.assertEqual(live.push(2400,frame())['type'],'warming_up')
        for index in range(1,16):result=live.push(2400+index*100,frame())
        self.assertEqual(result['type'],'prediction')
        self.assertEqual(result['decision']['state'],'stabilizing')
        self.assertEqual(result['decision']['stable_count'],1)

    def test_live_rejection_does_not_stop_stream_or_leak_previous_word(self):
        from demo.test_recognition import result as prediction
        predictor=MagicMock();predictor.predict.return_value=prediction()
        live=LiveSession('asl',predictor)
        for index in range(26):result=live.push(index*100,frame())
        self.assertEqual(result['decision']['label'],'apple')
        predictor.predict.return_value=prediction(.4)
        for index in range(26,31):result=live.push(index*100,frame())
        self.assertEqual(result['decision']['state'],'unknown')
        self.assertIsNone(result['decision']['label'])
        predictor.predict.return_value=prediction(label='dog')
        for index in range(31,36):result=live.push(index*100,frame())
        self.assertEqual(result['decision']['stable_count'],1)
        for index in range(36,46):result=live.push(index*100,frame())
        self.assertEqual(result['decision']['label'],'dog')

    def test_landmark_contract_and_timestamp_correction(self):
        live=LiveSession('asl',Predictor())
        for timestamp in (10,10,5):
            now,raw,_=live.landmark_frame(json.dumps({'timestamp_ms':timestamp,'frame':frame().tolist()}))
        self.assertEqual(now,12)
        for payload in ('[]','{}','not json',json.dumps({'timestamp_ms':1,'frame':[[0]]}),
                        json.dumps({'timestamp_ms':float('nan'),'frame':frame().tolist()})):
            with self.assertRaises((ValueError,TypeError)):live.landmark_frame(payload)
        invalid=frame();invalid[33,3]=2
        with self.assertRaises(ValueError):live.landmark_frame(json.dumps({'timestamp_ms':1,'frame':invalid.tolist()}))
        with self.assertRaises(ValueError):live.landmark_frame(' '*32_001)

    def test_v3_tracker_is_continuous_and_body_reference_is_preserved(self):
        pose=SimpleNamespace(pose_landmarks=[[SimpleNamespace(x=.3,y=.4,z=0,visibility=1) for _ in range(33)]])
        hands=SimpleNamespace(hand_landmarks=[],handedness=[])
        image=lambda **kw:SimpleNamespace(**kw)
        extractor=SimpleNamespace(mp=SimpleNamespace(Image=image,ImageFormat=SimpleNamespace(SRGB=1)),
                                  pose=MagicMock(),hands=MagicMock(),lock=MagicMock(),model_dir=Path('/test/models'))
        extractor.pose.detect.return_value=pose;extractor.hands.detect.return_value=hands
        video_hands=MagicMock();video_hands.detect_for_video.return_value=hands
        with patch('scripts.extraction.hand_extraction_v3._landmarker',return_value=(extractor.mp,video_hands)) as factory:
            live=LiveSession('sgsl',Predictor(),extractor,'v3')
            _,encoded=cv2.imencode('.jpg',np.zeros((720,1280,3),dtype=np.uint8))
            for timestamp in (10,10):
                now,raw,ref=live.image_frame(struct.pack('<d',timestamp)+encoded.tobytes())
                np.testing.assert_array_equal(raw[:33],ref[:33])
            self.assertEqual(now,11);self.assertEqual(factory.call_count,1)
            self.assertEqual(video_hands.detect_for_video.call_count,2)
            self.assertEqual(video_hands.detect_for_video.call_args.args[0].data.shape[1],640)
            self.assertEqual(extractor.pose.detect.call_args.args[0].data.shape[1],320)
            live.close();video_hands.close.assert_called_once()

    def test_websocket_acknowledges_frames_and_cleans_up(self):
        worker=MagicMock();worker.process.return_value={'type':'tracking','language':'asl'}
        fake_extractor=MagicMock()
        with patch('demo.server.V3Predictor',return_value=MagicMock()),patch('demo.extraction.V3Extractor',return_value=fake_extractor), \
             patch('demo.live.LiveSession',return_value=worker):
            with TestClient(app) as client:
                with client.websocket_connect('/api/live?language=asl') as socket:
                    self.assertEqual(socket.receive_json()['type'],'ready')
                    for index in range(25):
                        socket.send_json({'timestamp_ms':index*100,'frame':frame().tolist()})
                        self.assertEqual(socket.receive_json()['type'],'tracking')
                # Let an HTTP request run after disconnect so the finally cleanup completes.
                client.get('/')
            worker.close.assert_called_once();self.assertEqual(worker.process.call_count,25)

    def test_websocket_rejects_unknown_language_and_invalid_frame(self):
        with patch('demo.server.V3Predictor',return_value=MagicMock()),patch('demo.extraction.V3Extractor',return_value=MagicMock()):
            with TestClient(app) as client:
                with client.websocket_connect('/api/live?language=other') as socket:
                    self.assertEqual(socket.receive_json()['type'],'error')
                with client.websocket_connect('/api/live?language=asl') as socket:
                    self.assertEqual(socket.receive_json()['type'],'ready')
                    socket.send_text('bad json')
                    self.assertEqual(socket.receive_json()['type'],'error')


if __name__=='__main__':unittest.main()
