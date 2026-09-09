"""Export local C++ prefix-layer verification inputs from native-validated taps."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from ordinary_mil import load
from compare_ordinary import half_hash


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('resources',type=Path);parser.add_argument('reference',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--conv-index',type=int,choices=[0,1,2],default=0)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Output exists')
    info=json.loads((args.reference/'validation.json').read_text())
    if not info['native_match']:raise ValueError('Reference is not native-validated')
    constants,nodes=load(args.resources);node=[n for n in nodes if n['op']=='conv'][args.conv_index]
    input_shape=next(n['shape'] for n in nodes if n['name']==node['args']['x'])
    golden=re.findall(r'UINT64_C\(0x([0-9a-f]+)\)',(Path(__file__).resolve().parents[2]/'tests/pis_flow_ai_coreml_golden.hpp').read_text())
    arrays={'weights':constants[node['args']['weight']], 'bias':constants[node['args']['bias']]}
    for trial in range(3):
        with np.load(args.reference/f'{trial}.npz',allow_pickle=False) as data:
            for eye in range(2):
                out=data[f'out{eye}']
                if out.dtype!=np.float16 or out.shape!=(1,2,48,480) or half_hash(out.astype('<f2').tobytes())!=int(golden[trial*2+eye],16):
                    raise ValueError('Native final hash mismatch')
            for label,name,shape in [('input',node['args']['x'],input_shape),('expected',node['name'],(1,32,48,480))]:
                value=data[name]
                if value.shape!=shape or not np.array_equal(value.astype(np.float16).astype(value.dtype),value):raise ValueError('Tap contract mismatch')
                arrays[f'{label}-{trial}']=value.astype(np.float16)
    args.output.mkdir()
    for name,array in arrays.items():
        with (args.output/f'{name}.f16le').open('xb') as f:f.write(array.astype('<f2').tobytes())
    print('Exported local prefix-layer verification data; no runtime dependency on Core ML.')


if __name__=='__main__':main()
