"""V3 contracts and extraction parity. Synthetic weights are test-only, never deployed."""
import copy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from fractions import Fraction
import unittest
from unittest.mock import patch

import numpy as np
import torch
from fastapi.testclient import TestClient

from demo.inference import BASELINE, ROOT
from demo.sgsl import DEFAULT_CHECKPOINT as V2_CHECKPOINT
from demo.v3 import V3Predictor, V3_API_VERSION, V3_DATASET_FINGERPRINT, V3_FEATURE_CONFIG, reference_intervals, v3_features
from demo.server import app
from scripts.extraction import hand_extraction_v3 as training
from scripts.feasibility_baseline.train_module_v3_gru import LandmarkDataset, PoseGRU, read_csv
from scripts.experiments.sgsl_adaptation_common import sha256_value


def fixture_run(folder, seed=7, fold=1):
    """Random architecture fixture: validates wiring only, not recognition accuracy."""
    path = Path(folder) / f'fold_{fold}_seed_{seed}' / 'best.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    classes = [r['normalized_gloss'] for r in sorted(read_csv(BASELINE/'metadata/selected_classes.csv'), key=lambda r:int(r['class_index']))]
    config = {'dataset_fingerprint': V3_DATASET_FINGERPRINT, 'feature_configuration': copy.deepcopy(V3_FEATURE_CONFIG),
              'target_frames':64, 'feature_set':'coords_velocity_handlocal_bbox20',
              'model_architecture':'PoseGRU_v3_192xBiGRU160x2_attention', 'experiment':'finetune',
              'finetune_variant':'ft2_hand_dropout', 'fold':fold, 'seed':seed, 'view_regime':'all_views'}
    run = {**{k:config[k] for k in ('dataset_fingerprint','experiment','finetune_variant','fold','seed','view_regime')},
           'run_configuration':config, 'run_fingerprint':sha256_value(config), 'best_epoch':1, 'complete':True,
           'test_signer':f'signer_{fold:02d}', 'validation_signer':f'signer_{fold+1:02d}',
           'feature_version':V3_FEATURE_CONFIG['feature_version'], 'metrics':{'total':108,'top1':.5}}
    torch.manual_seed(seed)
    archive = {**{k:run[k] for k in ('dataset_fingerprint','experiment','finetune_variant','fold','seed','view_regime','run_fingerprint','best_epoch','feature_version')},
               'classes':35,'class_names':classes,'input_size':651,'state':PoseGRU(651,35).state_dict()}
    torch.save(archive,path);path.with_name('complete.json').write_text(json.dumps(run))
    return path


def reference_clip():
    raw = np.zeros((64,75,4), dtype=np.float32)
    raw[:,:33,3] = 1
    raw[:,11,:2] = [.3,.4];raw[:,12,:2] = [.7,.4]
    raw[15:46,33:54,3] = 1
    raw[15:46,33:54,0] = np.linspace(.2,.6,31)[:,None]
    raw[15:46,33:54,1] = .6
    return raw


class V3ContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = fixture_run(self.temp.name)

    def tearDown(self): self.temp.cleanup()

    def test_real_v2_checkpoint_is_rejected(self):
        if not V2_CHECKPOINT.exists(): self.skipTest('No historical V2 checkpoint')
        with self.assertRaisesRegex(ValueError,'V3 dataset'):
            V3Predictor([V2_CHECKPOINT])

    def test_configuration_fingerprint_and_missing_metadata_rejected(self):
        original = json.loads(self.path.with_name('complete.json').read_text())
        for field,value in (('detector_mode','IMAGE'),('max_hand_input_width',320),('min_tracking_confidence',.5)):
            run = copy.deepcopy(original)
            run['run_configuration']['feature_configuration']['hand_extraction'][field] = value
            self.path.with_name('complete.json').write_text(json.dumps(run))
            with self.assertRaisesRegex(ValueError,'configuration D'): V3Predictor([self.path])
        run=copy.deepcopy(original);run['run_configuration']['target_frames']=32
        self.path.with_name('complete.json').write_text(json.dumps(run))
        with self.assertRaisesRegex(ValueError,'preprocessing'): V3Predictor([self.path])
        run=copy.deepcopy(original);run['run_configuration']['extra_modified_field']=True
        self.path.with_name('complete.json').write_text(json.dumps(run))
        with self.assertRaisesRegex(ValueError,'fingerprint'): V3Predictor([self.path])
        self.path.with_name('complete.json').unlink()
        with self.assertRaisesRegex(ValueError,'missing'): V3Predictor([self.path])

    def test_fixed_reference_trim_matches_training_loader(self):
        reference=reference_clip();selected=reference.copy()
        selected[:,33:54,3]=1  # V3 sees hands outside the reference interval.
        selected[:,33:54,0]=np.linspace(.1,.9,64)[:,None]
        features,_,interval=v3_features(selected,reference)
        (start,end,_),(trim_start,trim_end)=reference_intervals(reference)
        raw_path=Path(self.temp.name)/'reference.npz';np.savez(raw_path,landmarks=reference)
        row={'landmark_file_full':str(raw_path),'active_start_frame':str(start),'active_end_frame':str(end)}
        self.assertEqual(training.reference_trim_bounds(row),(trim_start,trim_end))
        active_path=Path(self.temp.name)/'active.npz';np.savez(active_path,landmarks=selected[start:end+1])
        dataset=LandmarkDataset([{'landmark_file_bbox20':str(active_path),'class_index':'0','active_start_frame':str(start),
                                  'reference_trim_start_frame':str(trim_start),'reference_trim_end_frame':str(trim_end)}],
                                'coords_velocity_handlocal_bbox20',augment=False)
        np.testing.assert_array_equal(dataset[0][0].numpy(),features)
        modified=selected.copy();modified[:,33:,0]*=.5
        self.assertEqual(v3_features(modified,reference)[2],interval)
        with self.assertRaisesRegex(ValueError,'align'): v3_features(selected[:-1],reference)
        changed_body=selected.copy();changed_body[0,11,0]+=.01
        with self.assertRaisesRegex(ValueError,'body'): v3_features(changed_body,reference)

    def test_ensemble_is_probability_mean_and_rejects_mixed_folds(self):
        second=fixture_run(self.temp.name,seed=42)
        model=V3Predictor([self.path,second]);raw=reference_clip()
        result=model.predict(raw,raw)
        features,_,_=v3_features(raw,raw)
        with torch.inference_mode():
            expected=torch.stack([torch.softmax(m(torch.from_numpy(features).unsqueeze(0)),dim=1)[0] for m in model.models]).mean(dim=0).numpy()
        order=np.argsort(expected)[::-1][:3]
        self.assertEqual([x['label'] for x in result['top3']],[model.classes[i] for i in order])
        np.testing.assert_allclose([x['score'] for x in result['top3']],expected[order],atol=1e-7)
        self.assertIsNone(model.metadata()['test_top1'])
        wrong=fixture_run(self.temp.name,seed=1337,fold=2)
        with self.assertRaisesRegex(ValueError,'different folds'): V3Predictor([self.path,wrong])
        with self.assertRaisesRegex(ValueError,'distinct'): V3Predictor([self.path,self.path])
        empty=np.zeros_like(raw)
        self.assertEqual(model.predict(empty,empty)['status'],'insufficient_tracking')

    def test_ensemble_evaluation_matches_exact_loaded_members(self):
        second=fixture_run(self.temp.name,seed=42)
        model=V3Predictor([self.path,second])
        confusion=np.zeros((35,35),dtype=int);confusion[0,0]=54;confusion[0,1]=54
        report={**{k:model.runs[0][k] for k in ('dataset_fingerprint','fold','test_signer','validation_signer')},
                'valid':True,'pipeline':'v3','ensemble_method':'mean_probabilities','held_out_clips':108,
                'members':[{'checkpoint_sha256':d} for d in model.digests],
                'ensemble_metrics':{'total':108,'correct':54,'top1':.5,'confusion_matrix':confusion.tolist()}}
        path=Path(self.temp.name)/'evaluation.json';path.write_text(json.dumps(report))
        with patch.dict(os.environ,{'SGSL_EVALUATION_REPORT':str(path)}):
            metadata=V3Predictor([self.path,second]).metadata()
        self.assertEqual(metadata['test_top1'],.5)
        self.assertEqual(metadata['evaluation_source'],'local_held_out_landmarks')
        wrong=copy.deepcopy(report);wrong['members'][0]['checkpoint_sha256']='a'*64
        with self.assertRaisesRegex(ValueError,'loaded ensemble'):model.validate_evaluation(wrong)
        wrong=copy.deepcopy(report);wrong['ensemble_metrics']['correct']=53
        with self.assertRaisesRegex(ValueError,'invalid held-out'):model.validate_evaluation(wrong)
        wrong=copy.deepcopy(report);wrong['ensemble_metrics']['top1']=float('nan')
        with self.assertRaisesRegex(ValueError,'invalid held-out'):model.validate_evaluation(wrong)

    def test_default_missing_v3_stays_unavailable_but_asl_works(self):
        with patch.dict(os.environ, {'SGSL_PIPELINE':'v3','SGSL_CHECKPOINT':str(Path(self.temp.name)/'missing.pt'),'SGSL_CHECKPOINTS':''}):
            with TestClient(app) as client:
                meta=client.get('/api/models').json()
                self.assertEqual(meta['sgsl']['pipeline'],'v3');self.assertFalse(meta['sgsl']['ready'])
                self.assertIn('V3 trained files',meta['sgsl']['error']);self.assertTrue(meta['asl']['ready'])
                self.assertEqual(client.post('/api/capture',content=b'bad').status_code,503)
                raw=reference_clip()
                result=client.post('/api/predict/asl',json={'feature_version':'holistic_browser_v1','landmark_stage':'raw','frames':raw.tolist()})
                self.assertEqual(result.status_code,200)

    def test_v3_http_contract_and_capture_wiring(self):
        from demo.extraction import V3Extractor
        raw=reference_clip()
        # This checks HTTP wiring with synthetic weights/landmarks, not model
        # extraction. Real extraction parity is covered separately when the
        # private clip and hash-verified MediaPipe assets are available.
        with patch.dict(os.environ, {'SGSL_PIPELINE':'v3','SGSL_CHECKPOINT':str(self.path),'SGSL_CHECKPOINTS':''}), \
                patch.object(V3Extractor, '__init__', return_value=None), \
                patch.object(V3Extractor, 'close'):
            with TestClient(app) as client:
                self.assertIsInstance(app.state.extractor,V3Extractor)
                self.assertEqual(client.get('/api/model').json()['pipeline'],'v3')
                payload={'feature_version':V3_API_VERSION,'landmark_stage':'raw','frames':raw.tolist(),'reference_frames':raw.tolist()}
                result=client.post('/api/predict',json=payload)
                self.assertEqual(result.status_code,200,result.text);self.assertEqual(result.json()['pipeline'],'v3')
                payload.pop('reference_frames')
                self.assertEqual(client.post('/api/predict',json=payload).status_code,422)
                payload['feature_version']=V3_FEATURE_CONFIG['feature_version']
                self.assertEqual(client.post('/api/predict',json=payload).status_code,422)
                self.assertEqual(client.post('/api/predict',content=b' '*4_000_001).status_code,413)
                with patch.object(app.state.extractor,'extract',return_value=({'frames':raw,'reference_frames':raw},{'extraction_ms':1,'pipeline':'v3'})):
                    capture=client.post('/api/capture',content=b'test transport only',headers={'Content-Type':'video/webm'})
                    self.assertEqual(capture.status_code,200,capture.text)
                    self.assertEqual(capture.json()['pipeline'],'v3')

    def test_saved_prediction_verifier_and_hash_failure(self):
        from demo.verify_v3 import verify
        from scripts.experiments.sgsl_adaptation_common import sha256_file, write_csv
        work=Path(self.temp.name)/'selected';ref=Path(self.temp.name)/'reference'
        work.mkdir();ref.mkdir();raw=reference_clip()
        selected_path=work/'raw.npz';reference_path=ref/'raw.npz'
        np.savez(selected_path,landmarks=raw);np.savez(reference_path,landmarks=raw)
        result=V3Predictor([self.path]).predict(raw,raw,check_tracking=False)
        interval=result['active_interval'];top=result['top3']
        row={'sample_id':'fixture','signer':'signer_01','landmark_file_full':str(selected_path),
             'landmark_sha256':sha256_file(selected_path),'active_start_frame':interval['start'],
             'active_end_frame':interval['end'],'reference_trim_start_frame':interval['trim_start'],
             'reference_trim_end_frame':interval['trim_end']}
        write_csv(work/'derived_manifest.csv',[row])
        write_csv(ref/'derived_manifest.csv',[{**row,'landmark_file_full':str(reference_path),'landmark_sha256':sha256_file(reference_path)}])
        (work/'dataset_fingerprint.json').write_text(json.dumps({'dataset_fingerprint':V3_DATASET_FINGERPRINT}))
        write_csv(self.path.with_name('test_predictions.csv'),[{'sample_id':'fixture','true_class':top[0]['label'],
                  'top3':';'.join(f"{x['label']}:{x['score']}" for x in top),'confidence':top[0]['score']}])
        run=json.loads(self.path.with_name('complete.json').read_text());run['metrics']={'total':1,'top1':1.0}
        self.path.with_name('complete.json').write_text(json.dumps(run))
        self.assertEqual(verify(self.path,work,ref)['verified_predictions'],1)
        np.savez(reference_path,landmarks=raw+1)
        with self.assertRaisesRegex(ValueError,'hash mismatch'): verify(self.path,work,ref)

    def test_video_timestamps_resizing_and_tracker_cleanup(self):
        from demo.extraction import V2Extractor, V3Extractor
        from unittest.mock import MagicMock
        reference=reference_clip()[:16]
        timestamps=[];widths=[]
        hands=MagicMock()
        def detect(image,timestamp):
            timestamps.append(timestamp);widths.append(image.data.shape[1])
            return SimpleNamespace(hand_landmarks=[],handedness=[])
        hands.detect_for_video.side_effect=detect
        mp=SimpleNamespace(Image=lambda **kw:SimpleNamespace(**kw),ImageFormat=SimpleNamespace(SRGB='RGB'))
        frames=[SimpleNamespace(pts=value,time_base=Fraction(1,1000),to_ndarray=lambda **kw:np.zeros((720,1280,3),dtype=np.uint8))
                for value in [0,0,-1,None]+list(range(40,160,10))]
        container=MagicMock();container.__enter__.return_value=container
        container.streams.video=[SimpleNamespace(average_rate=30)]
        container.decode.side_effect=lambda stream:iter(frames)
        extractor=object.__new__(V3Extractor);extractor.model_dir=Path(self.temp.name)
        with patch.object(V2Extractor,'extract',return_value=(reference,{'decoded_frames':16})) as original, \
             patch.object(training,'_landmarker',return_value=(mp,hands)),patch('demo.extraction.av.open',return_value=container):
            _,metadata=extractor.extract(b'test only')
            original.assert_called_once_with(b'test only',allow_timestamp_correction=True)
            self.assertEqual(timestamps[:5],[0,1,2,100,101])
            self.assertTrue(all(b>a for a,b in zip(timestamps,timestamps[1:])))
            self.assertEqual(set(widths),{640});self.assertGreater(metadata['timestamp_corrections'],0)
            hands.close.assert_called_once()


@unittest.skipUnless((ROOT/'dataset/processed/signer_01/Apple/front.mp4').is_file(),'Requires private reference video')
class V3ExtractionTests(unittest.TestCase):
    def test_matches_training_extraction_and_resets_video_tracker(self):
        from demo.extraction import V3Extractor
        clip=ROOT/'dataset/processed/signer_01/Apple/front.mp4'
        extractor=V3Extractor()
        try:
            actual,info=extractor.extract(clip.read_bytes())
            with tempfile.TemporaryDirectory() as temp:
                raw_path=Path(temp)/'reference.npz'
                np.savez(raw_path,landmarks=actual['reference_frames'])
                start,end,_=reference_intervals(actual['reference_frames'])[0]
                row={'sample_id':'test_clip','landmark_file_full':str(raw_path),'output_path':str(clip),
                     'active_start_frame':str(start),'active_end_frame':str(end),
                     'source_file_sha256':training.sha256_file(clip),'landmark_sha256':training.sha256_file(raw_path)}
                target=Path(temp)/'selected.npz'
                training.extract_one(row,'D',extractor.model_dir,target)
                with np.load(target) as data: expected=data['landmarks']
                np.testing.assert_allclose(actual['frames'],expected,atol=2e-5,rtol=0)
            repeat,_=extractor.extract(clip.read_bytes())
            np.testing.assert_allclose(repeat['frames'],actual['frames'],atol=2e-5,rtol=0)
            np.testing.assert_array_equal(actual['frames'][:,:33],actual['reference_frames'][:,:33])
            self.assertEqual(info['hand_mode'],'VIDEO');self.assertEqual(info['hand_input_width'],640)
        finally: extractor.close()


if __name__=='__main__': unittest.main()
