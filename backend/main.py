import os
from datetime import datetime, timezone
from urllib.parse import urlparse
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

FEED_URL=os.getenv('SMN_RADAR_FEED_URL','').strip()
FEED_TOKEN=os.getenv('SMN_RADAR_FEED_TOKEN','').strip()
ALLOWED_HOSTS={'estaticos.smn.gob.ar'}
app=FastAPI(title='PSWC Radar Connector',version='0.1.0')
app.add_middleware(CORSMiddleware,allow_origins=['*'],allow_methods=['GET'],allow_headers=['*'])
last_checked=None

@app.get('/')
def root(): return {'service':'PSWC Radar Connector','status':'/api/status','frames':'/api/radar/frames'}

@app.get('/api/status')
def status(): return {'ready':bool(FEED_URL),'checked_at':last_checked,'source':'SMN authorized feed' if FEED_URL else 'not configured','message':'Configure a permitted SMN feed URL; no login or CAPTCHA is bypassed.' if not FEED_URL else 'Feed configured.'}

@app.get('/api/radar/frames')
async def frames():
 global last_checked
 if not FEED_URL: raise HTTPException(503,'SMN_RADAR_FEED_URL is not configured; no radar frames are fabricated.')
 if urlparse(FEED_URL).scheme!='https': raise HTTPException(400,'Feed URL must use HTTPS.')
 headers={'Accept':'application/json'}
 if FEED_TOKEN: headers['Authorization']=f'Bearer {FEED_TOKEN}'
 try:
  async with httpx.AsyncClient(timeout=20,follow_redirects=False) as client:
   response=await client.get(FEED_URL,headers=headers); response.raise_for_status(); payload=response.json()
  out=[]
  for f in payload.get('frames',[]):
   u=urlparse(str(f.get('image_url','')))
   if u.scheme=='https' and u.hostname in ALLOWED_HOSTS and f.get('timestamp'):
    out.append({'id':str(f.get('id','')),'timestamp':str(f['timestamp']),'radar':str(f.get('radar','SMN')),'product':str(f.get('product','reflectividad')),'image_url':f['image_url']})
  out.sort(key=lambda x:x['timestamp']); last_checked=datetime.now(timezone.utc).isoformat()
  return {'frames':out[-12:],'latest_time':out[-1]['timestamp'] if out else None,'note':'Only verified HTTPS SMN image-host URLs are accepted.'}
 except Exception as exc: raise HTTPException(502,f'Authorized feed request failed: {exc}')

@app.get('/api/radar/config')
def config(): return {'feed_configured':bool(FEED_URL),'expected_schema':{'frames':[{'id':'RMA4_...','timestamp':'2027-01-01T13:00:00Z','radar':'RMA4','product':'reflectividad','image_url':'https://estaticos.smn.gob.ar/...'}]}}
