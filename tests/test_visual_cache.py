import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from bha.data.visual_cache import validate_openclip_cache, activate_cache_manifest, capture_cache_manifest

class CacheTests(unittest.TestCase):
    def setUp(self):
        self.payload={'img_features':torch.zeros(2,1024), 'image_paths':['a/01.jpg','b/02.jpg'],
                      'metadata':{'model':'ViT-H-14','checkpoint':'weights.safetensors','split':'test',
                          'preprocess':'open_clip preprocess_val (deterministic Resize/CenterCrop)'}}
        self.env=patch.dict(os.environ,{},clear=False);self.env.start()
        os.environ.pop('BHA_OPENCLIP_MANIFEST',None)
    def tearDown(self): self.env.stop()
    def test_rejects_legacy_and_random(self):
        with self.assertRaises(ValueError):validate_openclip_cache({'img_features':torch.zeros(2,1024)},'features_test.pt')
        self.payload['metadata']['preprocess']='preprocess_train RandomResizedCrop'
        with self.assertRaises(ValueError):validate_openclip_cache(self.payload,'features_test.pt')
    def test_split_and_order(self):
        validate_openclip_cache(self.payload,'features_test.pt',image_paths=['a/01.jpg','b/02.jpg'])
        with self.assertRaises(ValueError):validate_openclip_cache(self.payload,'features_train.pt')
        with self.assertRaises(ValueError):validate_openclip_cache(self.payload,'features_test.pt',image_paths=['b/02.jpg','a/01.jpg'])
    def test_hash_and_training_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();p=root/'features_test.pt';p.write_bytes(b'original')
            manifest=root/'manifest.json';manifest.write_text(json.dumps({'files':{str(p):{'sha256':hashlib.sha256(b'original').hexdigest()}}}))
            os.environ['BHA_OPENCLIP_MANIFEST']=str(manifest)
            record=capture_cache_manifest();activate_cache_manifest({'openclip_cache_manifest':record})
            validate_openclip_cache(self.payload,p)
            p.write_bytes(b'altered-cache')
            with self.assertRaises(ValueError):validate_openclip_cache(self.payload,p)
            manifest.write_text('{}')
            with self.assertRaises(ValueError):activate_cache_manifest({'openclip_cache_manifest':record})

if __name__=='__main__':unittest.main()
