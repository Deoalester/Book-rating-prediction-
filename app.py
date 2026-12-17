"""Local prediction server. Run python app.py."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import joblib
from preview import render
import pandas as pd

ROOT = Path(__file__).resolve().parent
pipeline = joblib.load(ROOT/'rating.joblib')

def predict(data):
    if not isinstance(data,dict):
        raise ValueError
    row = {}
    for key in ['title','authors','publisher','language_code']:
        val = data[key]
        if not isinstance(val,str) or not 1 <= len(val.strip()) <= 500:
            raise ValueError
        row[key] = val.strip()
    for key,lo,hi in [('year',1900,2030),('num_pages',0,10000)]:
        value = str(data[key])
        if not value.isdecimal() or not lo <= int(value) <= hi:
            raise ValueError
        row[key] = int(value)
    return round(float(pipeline.predict(pd.DataFrame([row]))[0].clip(1,5)),2)

class Handler(BaseHTTPRequestHandler):
    def reply(self, body, mime='application/json', status=200):
        self.send_response(status)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path=='/':
            self.reply((ROOT/'index.html').read_bytes(),'text/html')
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path not in ('/predict','/card','/preview'):
            return self.send_error(404)
        try:
            n=int(self.headers.get('Content-Length',0))
            if not 0<n<=16384:
                raise ValueError
            data=json.loads(self.rfile.read(n))
            if not isinstance(data,dict): raise ValueError
            if self.path=='/preview': return self.reply(render(data),'image/png')
            result=predict(data)
            if self.path=='/card': return self.reply(render(data,result),'image/png')
        except (ValueError,TypeError,KeyError):
            return self.reply(b'{"error":"Check all six book details."}',status=400)
        self.reply(json.dumps({'rating':result}).encode())

if __name__=='__main__':
    print('Open http://127.0.0.1:8000')
    ThreadingHTTPServer(('127.0.0.1',8000),Handler).serve_forever()
