import os
import io
import csv
from typing import List, Dict
from fastapi import FastAPI, UploadFile, File, Request, Form
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image

from ..infer import predict, get_disease_info


APP_DIR = os.path.dirname(__file__)
TEMPLATES_DIR = os.path.join(APP_DIR, 'templates')
STATIC_DIR = os.path.join(APP_DIR, 'static')
DEFAULT_WEIGHTS = os.environ.get('WEIGHTS_PATH', os.path.join(os.getcwd(), 'models', 'resnet18.pt'))
DEFAULT_REPORT = os.environ.get('REPORT_PATH')

app = FastAPI(title='Comprehensive Black Pepper Disease Detection', 
              description='Detect 20+ diseases and conditions in black pepper plants',
              version='2.0.0')
app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# Disease categories for better organization
DISEASE_CATEGORIES = {
    'Fungal Diseases': [
        'black_pepper_anthracnose', 'black_pepper_foot_rot', 'black_pepper_leaf_blight',
        'black_pepper_powdery_mildew', 'black_pepper_stem_blight', 'black_pepper_root_rot',
        'black_pepper_cercospora_leaf_spot', 'black_pepper_alternaria_leaf_spot',
        'black_pepper_rust', 'black_pepper_black_spot'
    ],
    'Bacterial Diseases': [
        'black_pepper_bacterial_leaf_spot', 'black_pepper_bacterial_wilt',
        'black_pepper_crown_gall', 'black_pepper_soft_rot'
    ],
    'Viral Diseases': [
        'black_pepper_yellow_mottle_virus', 'black_pepper_mosaic_virus',
        'black_pepper_leaf_curl_virus', 'black_pepper_stunt_virus'
    ],
    'Nutritional Disorders': [
        'black_pepper_nitrogen_deficiency', 'black_pepper_phosphorus_deficiency',
        'black_pepper_potassium_deficiency', 'black_pepper_magnesium_deficiency',
        'black_pepper_iron_deficiency'
    ],
    'Environmental Disorders': [
        'black_pepper_sunburn', 'black_pepper_water_stress', 'black_pepper_salt_toxicity'
    ],
    'Healthy': ['black_pepper_healthy']
}


@app.get('/', response_class=HTMLResponse)
async def index(request: Request):
	return templates.TemplateResponse('index.html', { 'request': request })


@app.get('/batch', response_class=HTMLResponse)
async def batch(request: Request):
	return templates.TemplateResponse('batch.html', { 'request': request })


@app.get('/diseases', response_class=HTMLResponse)
async def diseases(request: Request):
	"""Display comprehensive disease information."""
	diseases_info = {}
	for category, diseases in DISEASE_CATEGORIES.items():
		diseases_info[category] = []
		for disease in diseases:
			info = get_disease_info(disease)
			diseases_info[category].append({
				'id': disease,
				'name': info['name'],
				'type': info['type'],
				'description': info['description'],
				'symptoms': info['symptoms'],
				'severity': info['severity']
			})
	
	return templates.TemplateResponse('diseases.html', {
		'request': request,
		'diseases_info': diseases_info
	})


@app.get('/api/diseases')
async def api_diseases():
	"""API endpoint to get all disease information."""
	diseases_info = {}
	for category, diseases in DISEASE_CATEGORIES.items():
		diseases_info[category] = []
		for disease in diseases:
			info = get_disease_info(disease)
			diseases_info[category].append({
				'id': disease,
				'name': info['name'],
				'type': info['type'],
				'description': info['description'],
				'symptoms': info['symptoms'],
				'severity': info['severity']
			})
	
	return JSONResponse(diseases_info)


@app.post('/api/predict')
async def api_predict(file: UploadFile = File(...), model_name: str = Form("resnet18")):
	try:
		bytes_data = await file.read()
		image = Image.open(io.BytesIO(bytes_data)).convert('RGB')
		tmp_path = os.path.join('/tmp', f'upload_{os.getpid()}_{file.filename}')
		image.save(tmp_path)
		
		# Try the requested model, fall back to resnet18 if it fails
		try:
			res = predict(tmp_path, DEFAULT_WEIGHTS, image_size=224, report=DEFAULT_REPORT, model_name=model_name)
		except Exception as model_error:
			if model_name != "resnet18":
				print(f"Model {model_name} failed, falling back to ResNet18: {model_error}")
				res = predict(tmp_path, DEFAULT_WEIGHTS, image_size=224, report=DEFAULT_REPORT, model_name="resnet18")
				res['model_warning'] = f"Requested model '{model_name}' not available. Used ResNet18 instead."
			else:
				raise model_error
		
		try:
			os.remove(tmp_path)
		except Exception:
			pass
		return JSONResponse(res)
	except Exception as e:
		return JSONResponse({ 'error': str(e) }, status_code=400)


@app.post('/api/predict-multi')
async def api_predict_multi(files: List[UploadFile] = File(...), model_name: str = Form("resnet18")):
	results = []
	for f in files:
		try:
			data = await f.read()
			img = Image.open(io.BytesIO(data)).convert('RGB')
			tmp_path = os.path.join('/tmp', f'batch_{os.getpid()}_{f.filename}')
			img.save(tmp_path)
			res = predict(tmp_path, DEFAULT_WEIGHTS, image_size=224, report=DEFAULT_REPORT, model_name=model_name)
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
async def api_predict_multi_csv(files: List[UploadFile] = File(...), model_name: str = Form("resnet18")):
	rows = []
	for f in files:
		try:
			data = await f.read()
			img = Image.open(io.BytesIO(data)).convert('RGB')
			tmp_path = os.path.join('/tmp', f'batch_{os.getpid()}_{f.filename}')
			img.save(tmp_path)
			res = predict(tmp_path, DEFAULT_WEIGHTS, image_size=224, report=DEFAULT_REPORT, model_name=model_name)
			rows.append({
				'image': f.filename,
				'disease': res['disease'],
				'disease_name': res['disease_name'],
				'disease_type': res['disease_type'],
				'confidence': res['confidence'],
				'severity_score': res['severity_score'],
				'severity_level': res['severity_level'],
				'survival_rate': res['survival_rate'],
				'recommendation': res['recommendation'],
			})
			try:
				os.remove(tmp_path)
			except Exception:
				pass
		except Exception as e:
			rows.append({ 
				'image': f.filename, 
				'disease': '', 
				'disease_name': '', 
				'disease_type': '',
				'confidence': '', 
				'severity_score': '', 
				'severity_level': '',
				'survival_rate': '', 
				'recommendation': f'ERROR: {e}' 
			})

	csv_path = os.path.join('/tmp', f'predictions_{os.getpid()}.csv')
	with open(csv_path, 'w', newline='') as fp:
		writer = csv.DictWriter(fp, fieldnames=[
			'image', 'disease', 'disease_name', 'disease_type', 
			'confidence', 'severity_score', 'severity_level', 
			'survival_rate', 'recommendation'
		])
		writer.writeheader()
		writer.writerows(rows)
	return FileResponse(csv_path, filename='predictions.csv', media_type='text/csv')
