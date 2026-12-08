import io
import unittest
from PIL import Image
from fastapi.testclient import TestClient
from app import create_app

class FakePredictor:
    def predict(self, image, score):
        return {'image_size': {'width': image.width, 'height': image.height},
                'detections': [], 'inference_ms': 1.0}

class APITests(unittest.TestCase):
    def test_valid_and_invalid_requests(self):
        raw=io.BytesIO();Image.new('RGB',(20,30)).save(raw,format='PNG')
        with TestClient(create_app(FakePredictor())) as client:
            self.assertTrue(client.get('/health').json()['model_ready'])
            self.assertEqual(client.get('/').status_code,200)
            response=client.post('/predict',content=raw.getvalue())
            self.assertEqual(response.status_code,200)
            self.assertEqual(response.json()['score_threshold'],0.8)
            self.assertGreaterEqual(response.json()['server_ms'],0)
            self.assertEqual(client.post('/predict',content=b'bad').status_code,400)
            self.assertEqual(client.post('/predict?score=2',content=raw.getvalue()).status_code,422)
            self.assertEqual(client.post('/predict',content=b'x'*(10*1024*1024+1)).status_code,413)

if __name__=='__main__':unittest.main()
