"""Import H180 assets and the unchanged motion library from a BFM-Zero checkout."""
import argparse, hashlib, json, shutil
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('bfm_zero',type=Path)
a=p.parse_args()
root=Path(__file__).resolve().parents[1]
src=a.bfm_zero/'humanoidverse/data'
dst=root/'data'
(dst/'h180_description').mkdir(parents=True,exist_ok=True)
shutil.copy2(src/'robots/h180/h180_29dof.xml',dst/'h180_description')
shutil.copytree(src/'robots/h180/meshes_lowpoly',dst/'h180_description/meshes_lowpoly',dirs_exist_ok=True)
for name in ['lafan_h180_10s-clipped.pkl','lafan_h180_10s-clipped.manifest.json']:
    shutil.copy2(src/name,dst/name)
manifest=json.loads((dst/'lafan_h180_10s-clipped.manifest.json').read_text())
assert hashlib.sha256((dst/'lafan_h180_10s-clipped.pkl').read_bytes()).hexdigest()==manifest['sha256']
print('Imported H180 assets and verified motion-library hash')
