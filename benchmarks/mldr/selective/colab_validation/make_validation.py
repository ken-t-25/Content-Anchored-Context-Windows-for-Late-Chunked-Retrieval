"""Create a T4 notebook with self-contained, restorable output blocks."""
import json
from validation_protocol import DIR,HERE,sha
LAUNCH='''# Upload mldr-panel.zip through the Files sidebar, then run this cell.
from pathlib import Path
from IPython.display import display, HTML
import base64, os, hashlib, subprocess, sys, torch, zipfile, tempfile
assert torch.cuda.is_available(), 'Select a GPU. There is no CPU fallback.'
print(torch.cuda.get_device_name(),flush=True)
panel=Path('/content/mldr-panel.zip')
expected='__PANEL__'
assert hashlib.sha256(panel.read_bytes()).hexdigest()==expected
work=Path('/content/ml-dr-next')
work.mkdir(exist_ok=True)
def unpack(file,dest):
    with zipfile.ZipFile(file) as z:
        assert z.testzip() is None and all((dest/k).resolve().is_relative_to(dest) for k in z.namelist())
        z.extractall(dest)
unpack(panel,work)
if Path('/content/validation-resume.zip').is_file():
    unpack('/content/validation-resume.zip',work/'blocks')
runner=work/'validation_gpu.py'
runner.write_bytes(base64.b64decode('__SOURCE__'))
assert hashlib.sha256(runner.read_bytes()).hexdigest()=='__SCRIPT__'
env=dict(os.environ,USE_TF='0',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_DISABLE_XET='1',HF_HUB_DISABLE_PROGRESS_BARS='1',PANEL_HASH=expected)
subprocess.run([sys.executable,'-m','pip','install','-q','transformers==4.57.0','huggingface-hub==0.35.3','einops','filelock'],env=env,check=True)
def preserve(p):
    payload=p.read_bytes()
    h=hashlib.sha256(payload).hexdigest()
    link="data:application/octet-stream;base64,"+base64.b64encode(payload).decode('ascii')
    display(HTML(f'<a download="{p.name}" href="{link}">MLDR block {p.name} SHA256 {h}</a>'))
print('START GPU VALIDATION', flush=True)
with subprocess.Popen([sys.executable,'-u',runner.name],cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as worker:
    for line in worker.stdout:
        if line.startswith('CHECKPOINT '):
            _,name,h=line.split()
            assert hashlib.sha256((work/name).read_bytes()).hexdigest()==h
            preserve(work/name)
        else:
            print(line.rstrip(),flush=True)
    status=worker.wait()
assert status==0, 'Check the last worker log. Reuse existing blocks on retry.'
print('COMPLETE',len(list((work/'blocks').glob('*.npz'))),'verified blocks')
'''

if __name__=="__main__":
    source=(HERE/"validation_gpu.py").read_bytes()
    import base64
    code=LAUNCH.replace("__PANEL__",json.loads((DIR/"protocol.json").read_bytes())["sha256"]).replace("__SOURCE__",base64.b64encode(source).decode()).replace("__SCRIPT__",sha(source))
    compile(code,"notebook","exec")
    compile(source,"worker","exec")
    doc={"nbformat":4,"nbformat_minor":4,"metadata":{"accelerator":"GPU","colab":{"gpuType":"T4"},"kernelspec":{"name":"python3","display_name":"Python 3"}},
         "cells":[dict(cell_type="markdown",metadata={},source=["# CSC2508 · MLDR train · 7,326 queries\n","Use a T4. Upload mldr-panel.zip to the Files sidebar. Results are embedded below by batch. The readable runner is in benchmarks/mldr/selective/colab_validation/validation_gpu.py."]),
                  dict(cell_type="code",metadata={},source=code.splitlines(True),outputs=[],execution_count=None)]}
    with (DIR/"CSC2508-MLDR-7326.ipynb").open("x") as f:
        json.dump(doc,f)
    print(sha(source))
