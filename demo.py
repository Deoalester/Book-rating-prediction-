"""Record frames from the live card endpoints. Requires ffmpeg on PATH."""
import json,subprocess
from urllib.request import urlopen,Request
from pathlib import Path
from preview import fields
sample=['The Known World','Edward P. Jones','Amistad','eng','2006','388']
def request(path,data):
    with urlopen(Request('http://127.0.0.1:8000/'+path,json.dumps(data).encode(),
                         {'Content-Type':'application/json'})) as r:
        return r.read()
if __name__=='__main__':
    data={}
    process=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','image2pipe','-framerate','8',
        '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart','demo.mp4'],stdin=subprocess.PIPE)
    def show(frame,n):
        for _ in range(n):
            process.stdin.write(frame)
    show(request('preview',data),12)
    for (key,_),value in zip(fields,sample):
        for i in range(len(value)):
            data[key]=value[:i+1]
            show(request('preview',data),1)
        show(request('preview',data),6)
    print(request('predict',data))
    result=request('card',data)
    Path('demo.png').write_bytes(result)
    show(result,40)
    process.stdin.close()
    assert process.wait()==0
