#!/usr/bin/env python3
"""Copy algorithm data only; record executable fingerprints without copying code."""
import argparse
import hashlib
import json
from pathlib import Path
import plistlib
import shutil


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('application', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    contents = args.application.resolve() / 'Contents'
    with (contents / 'Info.plist').open('rb') as f:
        info = plistlib.load(f)
    if args.destination.exists():
        raise SystemExit('Destination already exists; snapshots are immutable')
    sources = {
        'Stitcher-Mac.bundle/case_00': contents / 'Frameworks/DualStitcher.framework/Versions/A/Resources/Stitcher-Mac.bundle/case_00',
        'ml_fis.framework/Resources/model': contents / 'Frameworks/ml_fis.framework/Resources/model',
        'ml_fis.framework/Resources/cfg': contents / 'Frameworks/ml_fis.framework/Resources/cfg',
    }
    binaries = [contents / 'MacOS/DJIStudio',
                contents / 'Frameworks/DualStitcher.framework/Versions/A/DualStitcher',
                contents / 'Frameworks/libdInfer.dylib',
                contents / 'Frameworks/libMNN.3.1.2.dylib',
                contents / 'Frameworks/ml_fis.framework/ml_fis',
                contents / 'Frameworks/openmcv2.framework/openmcv2',
                contents / 'Frameworks/DualStitcher.framework/Versions/A/Resources/default.metallib',
                contents / 'PlugIns/DJIStudioQuickLookHost.app/Contents/PlugIns/PanoPreview.appex/Contents/MacOS/PanoPreview']
    fingerprints = {str(p.relative_to(contents)): digest(p) for p in binaries}
    count = 0
    sums = []
    # Restrict the snapshot to algorithm data, including compiled Core ML graphs.
    executable_magic = {bytes.fromhex(x) for x in ('cffaedfe', 'cefaedfe', 'feedfacf', 'feedface', 'cafebabe', 'bebafeca', '7f454c46')}
    for relative, root in sources.items():
        for source in sorted(root.rglob('*')):
            if not source.is_file():
                continue
            with source.open('rb') as f:
                magic = f.read(4)
            if magic in executable_magic or source.suffix in ('.dylib', '.metallib'):
                raise SystemExit(f'Refusing executable resource {source}')
            target = args.destination / relative / source.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            sums.append(f'{digest(target)}  ./{target.relative_to(args.destination)}\n')
            count += 1
    (args.destination / 'SHA256SUMS').write_text(''.join(sums))
    (args.destination / 'source-fingerprints.json').write_text(json.dumps({
        'version': info['CFBundleShortVersionString'], 'build': info['CFBundleVersion'],
        'data_file_count': count, 'research_binary_sha256': fingerprints,
    }, indent=2) + '\n')
    print(f'{info["CFBundleShortVersionString"]} build {info["CFBundleVersion"]}: {count} data files; no private executables copied')


if __name__ == '__main__':
    main()
