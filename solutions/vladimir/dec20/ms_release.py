"""Подпись версии контрольными суммами файлов из доверенного комплекта."""
import hashlib,json,os
from pathlib import Path
from ms_engine import ROOT,CONTRACT

if __name__=='__main__':
    folder=Path(os.getenv('MS_MODELS',ROOT/'artifacts'))
    spec=dict(release=os.getenv('MS_RELEASE','2026.12.20'),schema=CONTRACT,
        stack='ms-dec20-202612-v1',decision='ms-decision-1m-v1',tf='ms-tf-utc-v1',
        files={f:hashlib.sha256((folder/f).read_bytes()).hexdigest() for f in
               ['dec20.joblib','decision.joblib','tf.joblib']})
    (folder/'release.json').write_text(json.dumps(spec,indent=2),encoding='utf8')
