import os
import io
import csv
from typing import List
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image

from ..infer import predict


APP_DIR = os.path.dirname(__file__)
TEMPLATES_DIR = os.path.join(APP_DIR, 'templates')
STATIC_DIR = os.path.join(APP_DIR, 'static')
DEFAULT_WEIGHTS = os.environ.get('WEIGHTS_PATH', os.path.join(os.getcwd(), 'models', 'resnet18.pt'))
DEFAULT_REPORT = os.environ.get('REPORT_PATH')

app = FastAPI(title='Black Pepper Disease Detection')
app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')
templates = Jinja2Templates(directory=TEMPLATES_DIR)


@app.get('/', response_class=HTMLResponse)
async def index(request: Request):
	return templates.TemplateResponse('index.html', { 'request': request })


@app.get('/batch', response_class=HTMLResponse)
async def batch(request: Request):
	return templates.TemplateResponse('batch.html', { 'request': request })


@app.post('/api/predict')
async def api_predict(file: UploadFile = File(...)):
	try:
		bytes_data = await file.read()
		image = Image.open(io.BytesIO(bytes_data)).convert('RGB')
		tmp_path = os.path.join('/tmp', f'upload_{os.getpid()}_{file.filename}')
		image.save(tmp_path)
		res = predict(tmp_path, DEFAULT_WEIGHTS, image_size=224, report=DEFAULT_REPORT)
		try:
			os.remove(tmp_path)
		except Exception:
			pass
		return JSONResponse(res)
	except Exception as e:
		return JSONResponse({ 'error': str(e) }, status_code=400)


@app.post('/api/predict-multi')
async def api_predict_multi(files: List[UploadFile] = File(...)):
	results = []
	for f in files:
		try:
			data = await f.read()
			img = Image.open(io.BytesIO(data)).convert('RGB')
			tmp_path = os.path.join('/tmp', f'batch_{os.getpid()}_{f.filename}')
			img.save(tmp_path)
			res = predict(tmp_path, DEFAULT_WEIGHTS, image_size=224, report=DEFAULT_REPORT)
			res['image'] = f.filename
			results.append(res)
			try:
				os.remove(tmp_path)
			except Exception:
				pass
		except Exception as e:
			results.append({ 'image': f.filename, 'error': str(e) })
	return JSONResponse({ 'results': results })


@app.post('/api/predict-multi-csv')
async def api_predict_multi_csv(files: List[UploadFile] = File(...)):
	rows = []
	for f in files:
		try:
			data = await f.read()
			img = Image.open(io.BytesIO(data)).convert('RGB')
			tmp_path = os.path.join('/tmp', f'batch_{os.getpid()}_{f.filename}')
			img.save(tmp_path)
			res = predict(tmp_path, DEFAULT_WEIGHTS, image_size=224, report=DEFAULT_REPORT)
			rows.append({
				'image': f.filename,
				'disease': res['disease'],
				'confidence': res['confidence'],
				'severity': res['severity'],
				'survival_rate': res['survival_rate'],
				'recommendation': res['recommendation'],
			})
			try:
				os.remove(tmp_path)
			except Exception:
				pass
		except Exception as e:
			rows.append({ 'image': f.filename, 'disease': '', 'confidence': '', 'severity': '', 'survival_rate': '', 'recommendation': f'ERROR: {e}' })

	csv_path = os.path.join('/tmp', f'predictions_{os.getpid()}.csv')
	with open(csv_path, 'w', newline='') as fp:
		writer = csv.DictWriter(fp, fieldnames=['image','disease','confidence','severity','survival_rate','recommendation'])
		writer.writeheader()
		writer.writerows(rows)
	return FileResponse(csv_path, filename='predictions.csv', media_type='text/csv')
